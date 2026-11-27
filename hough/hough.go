/*
Package hough provides straight line detection on grayscale edge images through
the standard Hough transform.

A typical pipeline is to first emphasize edges (for example with effect.Sobel or
segment.Threshold), and then let Lines vote the edge pixels into a rho/theta
accumulator and convert the surviving local maxima back into in-image segments.
The existing Sobel and edge detection functions are left untouched.
*/
package hough

import (
	"errors"
	"image"
	"image/color"
	"math"
	"sort"

	"github.com/anthonynsimon/bild/clone"
	"github.com/anthonynsimon/bild/parallel"
)

// Sentinel errors returned for invalid parameters or unsupported inputs.
var (
	// ErrNilImage is returned when the supplied image is nil.
	ErrNilImage = errors.New("hough: image must not be nil")
	// ErrThreshold is returned when Threshold is smaller than one.
	ErrThreshold = errors.New("hough: threshold must be at least 1")
	// ErrThetaStep is returned when the angular resolution is not in (0, pi).
	ErrThetaStep = errors.New("hough: theta step must be greater than 0 and at most pi")
	// ErrRhoStep is returned when the distance resolution is not positive.
	ErrRhoStep = errors.New("hough: rho step must be greater than 0")
	// ErrNeighborhood is returned when a suppression tolerance is negative.
	ErrNeighborhood = errors.New("hough: suppression tolerances must be greater than or equal to 0")
)

// Default parameter values applied when a corresponding Options field is zero.
const (
	DefaultThreshold         = 80
	DefaultThetaStep         = math.Pi / 180.0 // one degree
	DefaultRhoStep           = 1.0             // one pixel
	DefaultAngleTolerance    = 10 * math.Pi / 180.0
	DefaultDistanceTolerance = 2.0
)

// Line describes a single detected straight line.
//
// Theta is the angle in radians of the line's normal, measured from the
// positive X axis and ranging from 0 (inclusive) to pi (exclusive). Rho is the
// signed distance in pixels from the origin (the image's Bounds minimum) to
// the line along that normal, so that every line satisfies
// x*cos(Theta) + y*sin(Theta) = Rho.
//
// Start and End are the two points where the line intersects the image
// bounds, expressed in image coordinates, and therefore form the visible
// segment inside the image.
//
// Votes is the accumulator value that selected the line. Confidence is the
// share of edge pixels supporting it, computed as Votes divided by the total
// amount of edge pixels, and is always in the range 0.0 to 1.0.
type Line struct {
	Theta      float64
	Rho        float64
	Start      image.Point
	End        image.Point
	Votes      int
	Confidence float64
}

// Options configures the Hough transform.
//
// Threshold is the minimum accumulator vote count for a line to be reported.
// ThetaStep is the angular resolution in radians and RhoStep the distance
// resolution in pixels.
//
// AngleTolerance is the maximum normal-angle difference in radians and
// DistanceTolerance the maximum distance in pixels for two accumulator peaks
// to be considered the same physical line during non-maximum suppression.
// A single wide stroke or neighboring peaks belonging to one line are
// therefore reported only once. Increase them when thick edges still produce
// duplicates.
type Options struct {
	Threshold         int
	ThetaStep         float64
	RhoStep           float64
	AngleTolerance    float64
	DistanceTolerance float64
}

// DefaultOptions returns the options used when Lines receives nil.
func DefaultOptions() *Options {
	return &Options{
		Threshold:         DefaultThreshold,
		ThetaStep:         DefaultThetaStep,
		RhoStep:           DefaultRhoStep,
		AngleTolerance:    DefaultAngleTolerance,
		DistanceTolerance: DefaultDistanceTolerance,
	}
}

// normalize replaces a nil options pointer with the defaults and fills in any
// zero-valued resolution or tolerance field with its default, while keeping an
// explicitly configured Threshold untouched (validation rejects zero).
func (o *Options) normalize() *Options {
	if o == nil {
		return DefaultOptions()
	}

	cfg := *o
	if cfg.ThetaStep == 0 {
		cfg.ThetaStep = DefaultThetaStep
	}
	if cfg.RhoStep == 0 {
		cfg.RhoStep = DefaultRhoStep
	}
	if cfg.AngleTolerance == 0 {
		cfg.AngleTolerance = DefaultAngleTolerance
	}
	if cfg.DistanceTolerance == 0 {
		cfg.DistanceTolerance = DefaultDistanceTolerance
	}
	return &cfg
}

func (o *Options) validate() error {
	if o.Threshold < 1 {
		return ErrThreshold
	}
	if o.ThetaStep <= 0 || o.ThetaStep > math.Pi {
		return ErrThetaStep
	}
	if o.RhoStep <= 0 {
		return ErrRhoStep
	}
	if o.AngleTolerance < 0 || o.DistanceTolerance < 0 {
		return ErrNeighborhood
	}
	return nil
}

type candidate struct {
	thetaIdx int
	rhoIdx   int
	votes    int
}

// Lines detects straight lines in a grayscale edge image using the standard
// Hough transform.
//
// Every non-black pixel (channel value greater than zero) is treated as an
// edge pixel. Edge pixels are voted into a rho/theta accumulator using the
// supplied angular and distance resolutions. Cells reaching Threshold votes
// are reduced to local maxima with non-maximum suppression so that a wide line
// or adjacent peaks are not reported more than once, and each surviving peak is
// clipped against the image bounds to produce a concrete segment.
//
// A nil options pointer applies DefaultOptions. When options are supplied,
// zero-valued ThetaStep, RhoStep and suppression tolerances fall back to their
// defaults, while Threshold must be explicitly set to at least one.
//
// The result is ordered by descending confidence, with Theta and Rho as
// deterministic tie-breakers, so repeated runs on the same input yield the same
// sequence. An image without edges returns an empty slice and no error.
// A nil image or invalid options return an error instead.
func Lines(img image.Image, opts *Options) ([]Line, error) {
	if img == nil {
		return nil, ErrNilImage
	}

	// Normalize first so that zero-valued resolution and neighborhood fields
	// fall back to their defaults; validation then runs on the effective
	// configuration (and still rejects, for example, a negative threshold).
	cfg := opts.normalize()
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	bounds := img.Bounds()
	if bounds.Empty() {
		return []Line{}, nil
	}

	edgePixels := collectEdgePixels(img, bounds)
	if len(edgePixels) == 0 {
		return []Line{}, nil
	}

	// Vote in coordinates relative to the bounds minimum so that rho is the
	// distance from the image's origin, independent of where the rectangle is
	// placed on the coordinate plane.
	origin := bounds.Min
	localPixels := make([]image.Point, len(edgePixels))
	for i, p := range edgePixels {
		localPixels[i] = p.Sub(origin)
	}

	// The farthest possible distance from the origin to a corner.
	diag := math.Hypot(float64(bounds.Dx()-1), float64(bounds.Dy()-1))
	nTheta := int(math.Ceil(math.Pi / cfg.ThetaStep))

	// Rho axis: bin k is centered on rho = (k - offsetIdx) * RhoStep, so an
	// integer distance such as rho = 1 is represented exactly by a bin center.
	offsetIdx := int(math.Ceil(diag / cfg.RhoStep))
	nRho := 2*offsetIdx + 1

	accumulator := make([][]int, nTheta)
	for i := range accumulator {
		accumulator[i] = make([]int, nRho)
	}

	// Each theta column is independent, so rows of theta can be voted in
	// parallel without any shared writes.
	parallel.Line(nTheta, func(start, end int) {
		for ti := start; ti < end; ti++ {
			theta := float64(ti) * cfg.ThetaStep
			cos := math.Cos(theta)
			sin := math.Sin(theta)
			column := accumulator[ti]

			for _, p := range localPixels {
				rho := float64(p.X)*cos + float64(p.Y)*sin
				ri := int(math.Round(rho/cfg.RhoStep)) + offsetIdx
				if ri < 0 {
					ri = 0
				} else if ri >= nRho {
					ri = nRho - 1
				}
				column[ri]++
			}
		}
	})

	peaks := extractPeaks(accumulator, offsetIdx, cfg)
	if len(peaks) == 0 {
		return []Line{}, nil
	}

	lines := make([]Line, 0, len(peaks))
	for _, peak := range peaks {
		theta := float64(peak.thetaIdx) * cfg.ThetaStep
		rho := float64(peak.rhoIdx-offsetIdx) * cfg.RhoStep

		// Clip against the local rectangle, then translate endpoints back to
		// image coordinates so they line up with the supplied bounds.
		localBounds := image.Rect(0, 0, bounds.Dx(), bounds.Dy())
		start, end, ok := clipLine(localBounds, theta, rho)
		if !ok {
			continue
		}
		start = start.Add(origin)
		end = end.Add(origin)

		lines = append(lines, Line{
			Theta:      theta,
			Rho:        rho,
			Start:      start,
			End:        end,
			Votes:      peak.votes,
			Confidence: float64(peak.votes) / float64(len(edgePixels)),
		})
	}

	sortLines(lines)

	return lines, nil
}

// collectEdgePixels returns the image coordinates of every non-black pixel.
// Gray images are read directly; any other image is converted to RGBA first.
func collectEdgePixels(img image.Image, bounds image.Rectangle) []image.Point {
	w, h := bounds.Dx(), bounds.Dy()
	points := make([]image.Point, 0, w*h/4)

	switch src := img.(type) {
	case *image.Gray:
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				if src.Pix[(y-src.Rect.Min.Y)*src.Stride+(x-src.Rect.Min.X)] > 0 {
					points = append(points, image.Pt(x, y))
				}
			}
		}
	case *image.Gray16:
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				if src.Pix[(y-src.Rect.Min.Y)*src.Stride+(x-src.Rect.Min.X)*2] > 0 ||
					src.Pix[(y-src.Rect.Min.Y)*src.Stride+(x-src.Rect.Min.X)*2+1] > 0 {
					points = append(points, image.Pt(x, y))
				}
			}
		}
	default:
		rgba := clone.AsRGBA(img)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				// Grayscale edge maps have identical R, G and B channels.
				if rgba.Pix[y*rgba.Stride+x*4] > 0 {
					points = append(points, image.Pt(x+bounds.Min.X, y+bounds.Min.Y))
				}
			}
		}
	}

	return points
}

// extractPeaks reduces the accumulator to one line candidate per geometric
// line.
//
// Every cell reaching the threshold is considered, ordered strongest first
// (with lower theta and rho as deterministic tie-breakers). A cell is kept
// only when no already-accepted peak describes the same geometric line within
// the configured angle/distance tolerances. This works directly on geometric
// parameters rather than adjacent bins, so the spread-out, sometimes
// non-adjacent peaks that quantization produces for one physical line all
// collapse onto a single representative — the strongest one, which for an
// axis-aligned line sits on its canonical angle. The 0/pi seam is handled by
// comparing both the direct and the mirrored (rho-negated) parameterization.
func extractPeaks(accumulator [][]int, offsetIdx int, opts *Options) []candidate {
	nTheta := len(accumulator)
	nRho := 0
	if nTheta > 0 {
		nRho = len(accumulator[0])
	}

	candidates := make([]candidate, 0)
	for ti := 0; ti < nTheta; ti++ {
		for ri := 0; ri < nRho; ri++ {
			if accumulator[ti][ri] >= opts.Threshold {
				candidates = append(candidates, candidate{
					thetaIdx: ti,
					rhoIdx:   ri,
					votes:    accumulator[ti][ri],
				})
			}
		}
	}

	// Strongest first; theta and then rho break ties so output is stable. On an
	// equal-vote ridge the lower theta wins, which keeps axis-aligned lines on
	// their canonical angle.
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].votes != candidates[j].votes {
			return candidates[i].votes > candidates[j].votes
		}
		if candidates[i].thetaIdx != candidates[j].thetaIdx {
			return candidates[i].thetaIdx < candidates[j].thetaIdx
		}
		return candidates[i].rhoIdx < candidates[j].rhoIdx
	})

	peaks := make([]candidate, 0, len(candidates))
	for _, c := range candidates {
		suppressed := false
		for _, p := range peaks {
			if isNeighbor(c, p, opts, nTheta, offsetIdx) {
				suppressed = true
				break
			}
		}
		if !suppressed {
			peaks = append(peaks, c)
		}
	}

	return peaks
}

// isNeighbor reports whether two accumulator peaks describe the same geometric
// line within the configured geometric tolerances. Because a line has two
// equivalent parameterizations that meet at the 0/pi seam, both the direct and
// the mirrored (theta shifted by pi, rho negated) pairing are considered and
// the closer one is used. Two peaks are neighbors only when their normal
// angles differ by at most AngleTolerance and their signed distances by at
// most DistanceTolerance under the same convention.
func isNeighbor(a, b candidate, opts *Options, nTheta, offsetIdx int) bool {
	rhoA := float64(a.rhoIdx-offsetIdx) * opts.RhoStep
	rhoB := float64(b.rhoIdx-offsetIdx) * opts.RhoStep

	deltaIdx := a.thetaIdx - b.thetaIdx
	directAngle := float64(absInt(deltaIdx)) * opts.ThetaStep

	// Mirrored pairing: shift one angle by a full half-circle and negate rho.
	mirroredIdx := deltaIdx
	if mirroredIdx < 0 {
		mirroredIdx += nTheta
	} else {
		mirroredIdx -= nTheta
	}
	mirroredAngle := float64(absInt(mirroredIdx)) * opts.ThetaStep

	if directAngle <= mirroredAngle {
		return directAngle <= opts.AngleTolerance &&
			math.Abs(rhoA-rhoB) <= opts.DistanceTolerance
	}
	return mirroredAngle <= opts.AngleTolerance &&
		math.Abs(-rhoA-rhoB) <= opts.DistanceTolerance
}

func absInt(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// clipLine intersects the infinite line x*cos(theta)+y*sin(theta)=rho with the
// image rectangle using the Liang–Barsky algorithm and returns the resulting
// segment endpoints in image coordinates.
func clipLine(bounds image.Rectangle, theta, rho float64) (image.Point, image.Point, bool) {
	dx := -math.Sin(theta)
	dy := math.Cos(theta)

	minX := float64(bounds.Min.X)
	minY := float64(bounds.Min.Y)
	maxX := float64(bounds.Max.X - 1)
	maxY := float64(bounds.Max.Y - 1)

	// A point on the line closest to the bounds minimum, used as the anchor.
	x0 := rho * math.Cos(theta)
	y0 := rho * math.Sin(theta)

	t0 := math.Inf(-1)
	t1 := math.Inf(1)

	clip := func(p, d, low, high float64) bool {
		if d == 0 {
			return p >= low && p <= high
		}
		lo := (low - p) / d
		hi := (high - p) / d
		if lo > hi {
			lo, hi = hi, lo
		}
		if lo > t0 {
			t0 = lo
		}
		if hi < t1 {
			t1 = hi
		}
		return t0 <= t1
	}

	if !clip(x0, dx, minX, maxX) || !clip(y0, dy, minY, maxY) {
		return image.Point{}, image.Point{}, false
	}

	start := image.Pt(roundHalfAway(x0+t0*dx), roundHalfAway(y0+t0*dy))
	end := image.Pt(roundHalfAway(x0+t1*dx), roundHalfAway(y0+t1*dy))

	// Floating point rounding can land one pixel outside the rectangle.
	start = clampPoint(start, bounds)
	end = clampPoint(end, bounds)

	// Canonicalize the segment direction so that identical lines always
	// report identical Start/End pairs: top-most point first, breaking ties
	// by the left-most point.
	if start.Y > end.Y || (start.Y == end.Y && start.X > end.X) {
		start, end = end, start
	}

	return start, end, true
}

func roundHalfAway(v float64) int {
	if v < 0 {
		return int(math.Ceil(v - 0.5))
	}
	return int(math.Floor(v + 0.5))
}

func clampPoint(p image.Point, bounds image.Rectangle) image.Point {
	if p.X < bounds.Min.X {
		p.X = bounds.Min.X
	} else if p.X > bounds.Max.X-1 {
		p.X = bounds.Max.X - 1
	}
	if p.Y < bounds.Min.Y {
		p.Y = bounds.Min.Y
	} else if p.Y > bounds.Max.Y-1 {
		p.Y = bounds.Max.Y - 1
	}
	return p
}

// sortLines orders lines by descending votes/confidence and then by ascending
// theta and rho, giving a fully deterministic result.
func sortLines(lines []Line) {
	sort.Slice(lines, func(i, j int) bool {
		if lines[i].Votes != lines[j].Votes {
			return lines[i].Votes > lines[j].Votes
		}
		if lines[i].Theta != lines[j].Theta {
			return lines[i].Theta < lines[j].Theta
		}
		return lines[i].Rho < lines[j].Rho
	})
}

// Render draws the supplied lines onto a copy of the source image and returns
// it. Stroke is the color used for each segment; a nil stroke defaults to red.
// It is a convenience for visually inspecting the output of Lines.
func Render(img image.Image, lines []Line, stroke color.Color) *image.RGBA {
	if img == nil {
		return &image.RGBA{}
	}

	dst := clone.AsRGBA(img)
	if stroke == nil {
		stroke = color.RGBA{R: 255, A: 255}
	}

	r, g, b, a := stroke.RGBA()
	paint := color.RGBA{
		R: uint8(r >> 8),
		G: uint8(g >> 8),
		B: uint8(b >> 8),
		A: uint8(a >> 8),
	}

	for _, l := range lines {
		drawSegment(dst, l.Start, l.End, paint)
	}

	return dst
}

// drawSegment paints a one-pixel-wide segment using a DDA line rasterizer.
func drawSegment(dst *image.RGBA, start, end image.Point, c color.RGBA) {
	dx := end.X - start.X
	dy := end.Y - start.Y
	steps := absInt(dx)
	if absInt(dy) > steps {
		steps = absInt(dy)
	}
	if steps == 0 {
		setPixel(dst, start, c)
		return
	}

	incX := float64(dx) / float64(steps)
	incY := float64(dy) / float64(steps)
	x := float64(start.X)
	y := float64(start.Y)
	for i := 0; i <= steps; i++ {
		setPixel(dst, image.Pt(roundHalfAway(x), roundHalfAway(y)), c)
		x += incX
		y += incY
	}
}

func setPixel(dst *image.RGBA, p image.Point, c color.RGBA) {
	if !p.In(dst.Bounds()) {
		return
	}
	pos := dst.PixOffset(p.X, p.Y)
	dst.Pix[pos+0] = c.R
	dst.Pix[pos+1] = c.G
	dst.Pix[pos+2] = c.B
	dst.Pix[pos+3] = c.A
}
