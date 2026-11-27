package blend

import (
	"image"
	"math"
	"sync"

	"github.com/anthonynsimon/bild/clone"
	"github.com/anthonynsimon/bild/parallel"
)

// Poisson blending tuning constants. The linear system produced by the
// discretized Poisson equation is symmetric positive definite, so red-black
// successive over-relaxation is guaranteed to converge. Values are solved on
// the 0..255 channel scale.
const (
	// poissonMaxIterations bounds the work even on very large regions.
	poissonMaxIterations = 10000
	poissonTolerance     = 1e-3
	// poissonOmegaCap keeps the relaxation factor away from 2.0, where SOR
	// loses its damping and rounding errors slow convergence down.
	poissonOmegaCap = 1.95
)

// optimalSOROmega returns the analytically optimal successive over-relaxation
// factor for a 5-point Laplacian on an m x n grid with Dirichlet boundaries:
//
//	rho = (cos(pi/(m+1)) + cos(pi/(n+1))) / 2   (Jacobi spectral radius)
//	omega* = 2 / (1 + sqrt(1 - rho^2))
//
// The region may contain pinned or irregular cells, in which case the grid is
// only an approximation, but the factor remains a safe, convergent choice for
// the symmetric positive definite system.
func optimalSOROmega(regionW, regionH int) float64 {
	cx := math.Cos(math.Pi / float64(regionW+1))
	cy := math.Cos(math.Pi / float64(regionH+1))
	rho := (cx + cy) / 2.0
	omega := 2.0 / (1.0 + math.Sqrt(math.Max(0, 1.0-rho*rho)))
	if omega > poissonOmegaCap {
		omega = poissonOmegaCap
	}
	return omega
}

// poissonCell holds the per-pixel state of one unknown in the Poisson system.
type poissonCell struct {
	tx, ty int // coordinates on the target image
	// rhs is the constant term of the linear equation per RGB channel.
	rhs [3]float64
	// current holds the most recent solution values for the RGB channels.
	current [3]float64
	// activeNeighbors links the cell to other unknowns inside the mask.
	activeNeighbors []int
	// neighborCount is the number of in-target neighbours (active plus
	// fixed boundary neighbours), i.e. the diagonal coefficient of the row.
	neighborCount int
	// pinned cells are not part of the system: their value is fixed to the
	// target pixel and they act as Dirichlet boundary conditions.
	pinned bool
}

// PoissonBlend seamlessly blends a source image into a target image using
// gradient-domain (Poisson) editing. The binary mask selects which source
// pixels participate: mask pixels whose value is non-zero are blended, the
// rest of the result is copied verbatim from the target.
//
// The mask shares the source's coordinate system and is placed on the target
// at the given offset, so a mask point (x, y) and source point (x, y) end up
// at target point (x+dx, y+dy). Inside the masked region the source's local
// gradients are preserved, while the boundary is constrained to the target
// pixels, which removes the color seam that plain alpha blending produces.
//
// The target, source and mask images are never modified. The returned image
// has the target's bounds. Empty masks, masks touching the image edge and
// offsets placing parts of the mask outside the target all produce a
// well-defined result: mask pixels landing outside the target are ignored and
// the remaining region is solved against the target boundary. The RGB
// channels are solved independently and alpha is taken from the target.
func PoissonBlend(target, source image.Image, mask image.Image, dx, dy int) *image.RGBA {
	result := clone.AsRGBA(target)
	tb := target.Bounds()

	// First pass: locate the active region (mask selected, inside target).
	region := image.Rectangle{Min: tb.Max, Max: tb.Min}
	activeCount := 0
	for ty := tb.Min.Y; ty < tb.Max.Y; ty++ {
		for tx := tb.Min.X; tx < tb.Max.X; tx++ {
			mx, my := tx-dx, ty-dy
			if !image.Pt(mx, my).In(mask.Bounds()) || !maskPixelOn(mask, mx, my) {
				continue
			}
			activeCount++
			if tx < region.Min.X {
				region.Min.X = tx
			}
			if ty < region.Min.Y {
				region.Min.Y = ty
			}
			if tx+1 > region.Max.X {
				region.Max.X = tx + 1
			}
			if ty+1 > region.Max.Y {
				region.Max.Y = ty + 1
			}
		}
	}

	// Nothing to blend: the target copy is returned unchanged.
	if activeCount == 0 {
		return result
	}

	regionW := region.Dx()
	regionH := region.Dy()
	indexOf := func(tx, ty int) int {
		return (ty-region.Min.Y)*regionW + (tx - region.Min.X)
	}

	cells := make([]poissonCell, regionW*regionH)
	active := make([]bool, len(cells))
	firstActive := -1

	sb := source.Bounds()
	clampSourceX := func(x int) int {
		if x < sb.Min.X {
			return sb.Min.X
		}
		if x >= sb.Max.X {
			return sb.Max.X - 1
		}
		return x
	}
	clampSourceY := func(y int) int {
		if y < sb.Min.Y {
			return sb.Min.Y
		}
		if y >= sb.Max.Y {
			return sb.Max.Y - 1
		}
		return y
	}

	// Second pass: build the unknowns and their source guidance.
	for ty := region.Min.Y; ty < region.Max.Y; ty++ {
		for tx := region.Min.X; tx < region.Max.X; tx++ {
			mx, my := tx-dx, ty-dy
			if !image.Pt(mx, my).In(mask.Bounds()) || !maskPixelOn(mask, mx, my) {
				continue
			}

			idx := indexOf(tx, ty)
			active[idx] = true
			if firstActive == -1 {
				firstActive = idx
			}

			cell := &cells[idx]
			cell.tx = tx
			cell.ty = ty
			pos := cell.pixelOffset(result.Stride, result.Rect.Min)
			for c := 0; c < 3; c++ {
				// Initial guess: the target pixel.
				cell.current[c] = float64(result.Pix[pos+c])
			}

			// Discrete Laplacian of the source: center minus the four
			// neighbours. Source samples outside the source bounds are
			// clamped to the edge.
			for c := 0; c < 3; c++ {
				center := sourceChannelAt(source, mx, my, c)
				cell.rhs[c] = 4*center -
					sourceChannelAt(source, clampSourceX(mx-1), my, c) -
					sourceChannelAt(source, clampSourceX(mx+1), my, c) -
					sourceChannelAt(source, mx, clampSourceY(my-1), c) -
					sourceChannelAt(source, mx, clampSourceY(my+1), c)
			}
		}
	}

	// Third pass: wire the neighbour graph. Inactive in-target neighbours are
	// Dirichlet boundaries fixed to the target. Their target value is folded
	// into the constant term, and the guidance field on a boundary-facing edge
	// switches from the source gradient to (target - source), which requires
	// adding back the clamped source neighbour that the Laplacian subtracted.
	hasFixedNeighbor := false
	for idx := range cells {
		if !active[idx] {
			continue
		}
		cell := &cells[idx]
		for _, d := range [4][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}} {
			nx, ny := cell.tx+d[0], cell.ty+d[1]
			if !image.Pt(nx, ny).In(tb) {
				continue
			}
			cell.neighborCount++
			// An active neighbour can only lie inside the region bounding
			// rectangle; anything else is a fixed target boundary.
			if image.Pt(nx, ny).In(region) && active[indexOf(nx, ny)] {
				cell.activeNeighbors = append(cell.activeNeighbors, indexOf(nx, ny))
			} else {
				hasFixedNeighbor = true
				nPos := (ny-result.Rect.Min.Y)*result.Stride + (nx-result.Rect.Min.X)*4
				nmx, nmy := nx-dx, ny-dy
				for c := 0; c < 3; c++ {
					cell.rhs[c] += float64(result.Pix[nPos+c]) +
						sourceChannelAt(source, clampSourceX(nmx), clampSourceY(nmy), c)
				}
			}
		}
		// A cell with no in-target neighbour (single-pixel target) cannot be
		// solved, so keep it fixed to the target.
		if cell.neighborCount == 0 {
			cell.pinned = true
		}
	}

	// When the mask covers the whole target with no boundary pixel to anchor
	// the system, the Laplacian matrix has a constant null space. Pin one
	// unknown to the target so the solution stays unique and deterministic.
	if !hasFixedNeighbor && firstActive >= 0 {
		cells[firstActive].pinned = true
	}

	omega := optimalSOROmega(regionW, regionH)
	solvePoisson(cells, active, regionW, regionH, omega)

	// Write the solved channels back, preserving the target alpha channel.
	for idx := range cells {
		if !active[idx] || cells[idx].pinned {
			continue
		}
		cell := &cells[idx]
		pos := cell.pixelOffset(result.Stride, result.Rect.Min)
		for c := 0; c < 3; c++ {
			v := cell.current[c]
			if v < 0 {
				v = 0
			} else if v > 255 {
				v = 255
			}
			result.Pix[pos+c] = uint8(v + 0.5)
		}
	}

	return result
}

// solvePoisson runs red-black successive over-relaxation on the RGB channels
// until the largest per-iteration update drops below the tolerance or the
// iteration budget is exhausted. Within each color phase, rows are updated in
// parallel because same-color cells never share an edge.
func solvePoisson(cells []poissonCell, active []bool, regionW, regionH int, omega float64) {
	var mu sync.Mutex

	for iter := 0; iter < poissonMaxIterations; iter++ {
		maxDelta := 0.0
		for phase := 0; phase < 2; phase++ {
			parallel.Line(regionH, func(start, end int) {
				localMax := 0.0
				for row := start; row < end; row++ {
					base := row * regionW
					for col := 0; col < regionW; col++ {
						idx := base + col
						if !active[idx] || cells[idx].pinned || (row+col)%2 != phase {
							continue
						}
						if delta := relaxCell(cells, idx, omega); delta > localMax {
							localMax = delta
						}
					}
				}
				mu.Lock()
				if localMax > maxDelta {
					maxDelta = localMax
				}
				mu.Unlock()
			})
		}
		if maxDelta < poissonTolerance {
			return
		}
	}
}

// relaxCell performs one SOR update of a single cell across all RGB channels
// and returns the largest absolute channel change. The equation solved is
//
//	neighborCount * f = sum(active neighbours f) + rhs
func relaxCell(cells []poissonCell, idx int, omega float64) float64 {
	cell := &cells[idx]
	denom := float64(cell.neighborCount)
	maxDelta := 0.0

	for c := 0; c < 3; c++ {
		sum := cell.rhs[c]
		for _, nIdx := range cell.activeNeighbors {
			sum += cells[nIdx].current[c]
		}
		gs := sum / denom
		updated := cell.current[c] + omega*(gs-cell.current[c])
		if d := absFloat(updated - cell.current[c]); d > maxDelta {
			maxDelta = d
		}
		cell.current[c] = updated
	}

	return maxDelta
}

// pixelOffset returns the byte offset of the cell in an RGBA pixel buffer.
func (c *poissonCell) pixelOffset(stride int, rectMin image.Point) int {
	return (c.ty-rectMin.Y)*stride + (c.tx-rectMin.X)*4
}

// absFloat returns the absolute value of x.
func absFloat(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

// sourceChannelAt returns the 0..255 value of one RGB channel (0=R, 1=G, 2=B)
// of a source pixel.
func sourceChannelAt(img image.Image, x, y, channel int) float64 {
	switch src := img.(type) {
	case *image.RGBA:
		pos := src.PixOffset(x, y)
		return float64(src.Pix[pos+channel])
	case *image.Gray:
		return float64(src.GrayAt(x, y).Y)
	case *image.NRGBA:
		pos := src.PixOffset(x, y)
		return float64(src.Pix[pos+channel])
	default:
		r, g, b, _ := img.At(x, y).RGBA()
		switch channel {
		case 0:
			return float64(r >> 8)
		case 1:
			return float64(g >> 8)
		case 2:
			return float64(b >> 8)
		}
	}
	return 0
}

// maskPixelOn reports whether the binary mask selects the pixel at (x, y).
// Any non-zero grayscale-equivalent value counts as selected, which matches
// the output of segment.Threshold and hand-drawn masks.
func maskPixelOn(mask image.Image, x, y int) bool {
	switch m := mask.(type) {
	case *image.Gray:
		return m.GrayAt(x, y).Y != 0
	case *image.RGBA:
		pos := m.PixOffset(x, y)
		return m.Pix[pos] != 0 || m.Pix[pos+1] != 0 || m.Pix[pos+2] != 0 || m.Pix[pos+3] != 0
	case *image.NRGBA:
		pos := m.PixOffset(x, y)
		return m.Pix[pos] != 0 || m.Pix[pos+1] != 0 || m.Pix[pos+2] != 0 || m.Pix[pos+3] != 0
	default:
		r, g, b, a := mask.At(x, y).RGBA()
		return r|g|b|a != 0
	}
}
