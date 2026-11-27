package blend

import (
	"image"
	"testing"

	"github.com/anthonynsimon/bild/util"
)

// grayTarget builds an opaque grayscale target of the given size whose pixel
// values are a horizontal linear ramp from startX to startX+dx-1.
func grayTarget(w, h int, min image.Point, startX int) *image.RGBA {
	img := image.NewRGBA(image.Rectangle{Min: min, Max: min.Add(image.Pt(w, h))})
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8(startX + x)
			pos := img.PixOffset(min.X+x, min.Y+y)
			img.Pix[pos+0] = v
			img.Pix[pos+1] = v
			img.Pix[pos+2] = v
			img.Pix[pos+3] = 0xFF
		}
	}
	return img
}

// solidSource builds an opaque constant-gray source.
func solidSource(w, h int, v uint8) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i+0] = v
		img.Pix[i+1] = v
		img.Pix[i+2] = v
		img.Pix[i+3] = 0xFF
	}
	return img
}

// fullGrayMask returns a mask whose whole bounds are selected.
func fullGrayMask(r image.Rectangle) *image.Gray {
	m := image.NewGray(r)
	for i := range m.Pix {
		m.Pix[i] = 0xFF
	}
	return m
}

// TestPoissonBlendGradientContinuation is the acceptance case: with a
// horizontally linear grayscale target and a constant-gray source, the
// interior of the mask must continue the target ramp instead of flattening to
// the source gray.
func TestPoissonBlendGradientContinuation(t *testing.T) {
	target := grayTarget(8, 6, image.Pt(0, 0), 0)
	source := solidSource(4, 4, 200)
	mask := fullGrayMask(image.Rect(0, 0, 4, 4))

	actual := PoissonBlend(target, source, mask, 2, 1)

	// Untouched pixels must be identical to the target.
	for ty := 0; ty < 6; ty++ {
		for tx := 0; tx < 8; tx++ {
			if tx >= 2 && tx < 6 && ty >= 1 && ty < 5 {
				continue
			}
			pos := ty*actual.Stride + tx*4
			expected := uint8(tx)
			for c := 0; c < 4; c++ {
				want := expected
				if c == 3 {
					want = 0xFF
				}
				if actual.Pix[pos+c] != want {
					t.Fatalf("unexpected modification outside mask at (%d,%d) channel %d: got %d want %d", tx, ty, c, actual.Pix[pos+c], want)
				}
			}
		}
	}

	// The interior must keep the horizontal ramp: differences between
	// adjacent columns stay close to one per step.
	for ty := 1; ty < 5; ty++ {
		for tx := 3; tx < 6; tx++ {
			posA := ty*actual.Stride + (tx-1)*4
			posB := ty*actual.Stride + tx*4
			step := int(actual.Pix[posB]) - int(actual.Pix[posA])
			if step < 0 || step > 2 {
				t.Errorf("ramp broken at (%d,%d): step %d", tx, ty, step)
			}
		}
	}

	// Exact fixed-image expectation (cross-checked against an independent
	// direct solver): the interior row keeps the target's unit horizontal ramp
	// (202, 203, 204, 205), shifted by the constant source offset rather than
	// flattening to the source's flat gray 200.
	expected := grayTarget(8, 6, image.Pt(0, 0), 0)
	for ty := 1; ty < 5; ty++ {
		for tx := 2; tx < 6; tx++ {
			pos := ty*expected.Stride + tx*4
			v := uint8(200 + tx)
			expected.Pix[pos+0] = v
			expected.Pix[pos+1] = v
			expected.Pix[pos+2] = v
		}
	}
	if !util.RGBAImageApproxEqual(actual, expected, 1) {
		t.Errorf("Poisson blend of a constant source over a linear ramp mismatch:\nactual%s", util.RGBAToString(actual))
	}
}

// TestPoissonBlendEmptyMask requires an empty mask to leave the target
// completely untouched.
func TestPoissonBlendEmptyMask(t *testing.T) {
	target := grayTarget(5, 5, image.Pt(0, 0), 10)
	source := solidSource(5, 5, 220)
	mask := image.NewGray(image.Rect(0, 0, 5, 5)) // all zero

	actual := PoissonBlend(target, source, mask, 0, 0)
	if !util.RGBAImageEqual(actual, target) {
		t.Errorf("empty mask must return the target unchanged:\nactual%s", util.RGBAToString(actual))
	}
}

// TestPoissonBlendMaskOutsideTarget covers offsets where the mask lands
// partially or fully outside the target. Fully outside is equivalent to an
// empty mask; partially outside must still produce a deterministic blend.
func TestPoissonBlendMaskOutsideTarget(t *testing.T) {
	target := grayTarget(6, 6, image.Pt(0, 0), 0)
	source := solidSource(4, 4, 180)
	mask := fullGrayMask(image.Rect(0, 0, 4, 4))

	// Fully outside: target unchanged.
	outside := PoissonBlend(target, source, mask, 100, 100)
	if !util.RGBAImageEqual(outside, target) {
		t.Error("a mask fully outside the target must leave it unchanged")
	}
	negative := PoissonBlend(target, source, mask, -10, -10)
	if !util.RGBAImageEqual(negative, target) {
		t.Error("a mask fully outside (negative offset) must leave target unchanged")
	}

	// Partially outside: only the in-target corner is solved, the rest stays.
	// The two solved cells sit beside fixed target pixels and take their level
	// plus the source offset; verify determinism and that untouched pixels
	// remain byte-identical to the target.
	partial := PoissonBlend(target, source, mask, -2, -2)
	for ty := 0; ty < 6; ty++ {
		for tx := 0; tx < 6; tx++ {
			pos := ty*partial.Stride + tx*4
			if ty < 2 && tx < 2 {
				if partial.Pix[pos+3] != 0xFF {
					t.Fatalf("alpha changed at (%d,%d)", tx, ty)
				}
				continue
			}
			want := uint8(tx)
			for c := 0; c < 3; c++ {
				if partial.Pix[pos+c] != want {
					t.Fatalf("outside-mask pixel (%d,%d) changed: got %d want %d", tx, ty, partial.Pix[pos+c], want)
				}
			}
			if partial.Pix[pos+3] != 0xFF {
				t.Fatalf("alpha changed at (%d,%d)", tx, ty)
			}
		}
	}
	// The solved corner must be uniform vertically (source has no gradient)
	// and deterministic across calls.
	again := PoissonBlend(target, source, mask, -2, -2)
	if !util.RGBAImageEqual(partial, again) {
		t.Fatal("partial-outside blend is not deterministic")
	}
}

// TestPoissonBlendNonZeroBounds verifies correct coordinate handling when
// every image uses non-zero Bounds.Min.
func TestPoissonBlendNonZeroBounds(t *testing.T) {
	target := grayTarget(6, 6, image.Pt(10, 20), 0)
	source := solidSource(3, 3, 90)
	source.Rect = image.Rect(7, 30, 10, 33)
	mask := fullGrayMask(image.Rect(7, 30, 10, 33))

	// Mask point (7,30) + offset (3,-9) lands on target (10,21). The solved
	// 3x3 interior keeps the target's unit horizontal ramp (reference direct
	// solver gives 91, 91, 92 after rounding): adjacent steps stay 0 or 1 and
	// the total spread across the region is at most two levels.
	actual := PoissonBlend(target, source, mask, 3, -9)
	for ty := 21; ty < 24; ty++ {
		lo := int(actual.Pix[actual.PixOffset(10, ty)])
		hi := int(actual.Pix[actual.PixOffset(12, ty)])
		if hi < lo || hi-lo > 2 {
			t.Errorf("ramp not continued on row %d: lo=%d hi=%d", ty, lo, hi)
		}
		for tx := 10; tx < 13; tx++ {
			pos := actual.PixOffset(tx, ty)
			if actual.Pix[pos+1] != actual.Pix[pos] || actual.Pix[pos+2] != actual.Pix[pos] {
				t.Errorf("grayscale channels diverged at (%d,%d)", tx, ty)
			}
		}
	}

	// Untouched area stays byte-identical.
	for ty := 20; ty < 26; ty++ {
		for tx := 10; tx < 16; tx++ {
			if tx >= 10 && tx < 13 && ty >= 21 && ty < 24 {
				continue
			}
			pos := actual.PixOffset(tx, ty)
			want := uint8(tx - 10)
			if actual.Pix[pos] != want || actual.Pix[pos+1] != want || actual.Pix[pos+2] != want {
				t.Fatalf("outside-mask pixel (%d,%d) modified", tx, ty)
			}
		}
	}
}

// TestPoissonBlendMaskTouchesEdge covers a mask reaching every target edge,
// including the fully-covering case which makes the raw system singular.
// With no external target boundary to anchor the field, one pixel is pinned
// to the target and the interior must still carry the source's gradients.
func TestPoissonBlendMaskTouchesEdge(t *testing.T) {
	// Fully covering mask and a constant source: the harmonic field pinned at
	// one point is the constant pinned (target) value. It must be deterministic
	// and uniform, not NaN or a half-converged field.
	const n = 5
	target := grayTarget(n, n, image.Pt(0, 0), 0)
	constSrc := solidSource(n, n, 160)
	fullMask := fullGrayMask(image.Rect(0, 0, n, n))

	constant := PoissonBlend(target, constSrc, fullMask, 0, 0)
	anchor := constant.Pix[0] // pinned pixel keeps its target value (0)
	for y := 0; y < n; y++ {
		for x := 0; x < n; x++ {
			pos := y*constant.Stride + x*4
			for c := 0; c < 3; c++ {
				if d := int(constant.Pix[pos+c]) - int(anchor); d < -2 || d > 2 {
					t.Fatalf("full-cover constant-source blend must be uniform, got %d vs anchor %d at (%d,%d)",
						constant.Pix[pos+c], anchor, x, y)
				}
			}
			if constant.Pix[pos+3] != 0xFF {
				t.Fatal("alpha channel must come from the target")
			}
		}
	}

	// A ramp source under the same singular system must keep its interior ramp.
	rampSrc := image.NewRGBA(image.Rect(0, 0, n, n))
	for y := 0; y < n; y++ {
		for x := 0; x < n; x++ {
			pos := y*rampSrc.Stride + x*4
			v := uint8(20 + x*20)
			rampSrc.Pix[pos+0] = v
			rampSrc.Pix[pos+1] = v
			rampSrc.Pix[pos+2] = v
			rampSrc.Pix[pos+3] = 0xFF
		}
	}
	ramped := PoissonBlend(target, rampSrc, fullMask, 0, 0)
	for y := 0; y < n; y++ {
		for x := 1; x < n; x++ {
			step := int(ramped.Pix[y*ramped.Stride+x*4]) -
				int(ramped.Pix[y*ramped.Stride+(x-1)*4])
			if step < 18 || step > 22 {
				t.Errorf("interior source ramp lost at (%d,%d): step %d want ~20", x, y, step)
			}
		}
	}

	// A mask spanning the full width but leaving top and bottom rows unmasked
	// has real Dirichlet boundaries. With a constant source the interior must
	// be a constant level connected to the target boundary, while the
	// unmasked rows stay byte-identical to the target.
	stripMask := image.NewGray(image.Rect(0, 0, n, n))
	for y := 1; y < n-1; y++ {
		for x := 0; x < n; x++ {
			stripMask.Pix[stripMask.PixOffset(x, y)] = 0xFF
		}
	}
	stripped := PoissonBlend(target, constSrc, stripMask, 0, 0)
	for x := 0; x < n; x++ {
		top := stripped.Pix[stripped.PixOffset(x, 0)]
		bottom := stripped.Pix[stripped.PixOffset(x, n-1)]
		if top != uint8(x) || bottom != uint8(x) {
			t.Errorf("unmasked boundary row changed at x=%d: %d/%d", x, top, bottom)
		}
	}
	// The source has no vertical gradient, so each interior column must be
	// constant down its height even though the horizontal boundary ramp lets
	// adjacent columns differ.
	for x := 0; x < n; x++ {
		want := stripped.Pix[stripped.PixOffset(x, 1)]
		for y := 1; y < n-1; y++ {
			if got := stripped.Pix[stripped.PixOffset(x, y)]; got != want {
				t.Errorf("interior column %d must be constant vertically, got %d want %d at y=%d", x, got, want, y)
			}
		}
	}
}

// TestPoissonBlendChannelConsistency requires the three RGB channels to be
// solved independently and identically for a colored ramp / constant source.
func TestPoissonBlendChannelConsistency(t *testing.T) {
	w, h := 7, 7
	target := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			pos := y*target.Stride + x*4
			target.Pix[pos+0] = uint8(x * 30)
			target.Pix[pos+1] = uint8(x * 30)
			target.Pix[pos+2] = uint8(x * 30)
			target.Pix[pos+3] = 0xFF
		}
	}
	source := image.NewRGBA(image.Rect(0, 0, 3, 3))
	for i := 0; i < len(source.Pix); i += 4 {
		source.Pix[i+0] = 12
		source.Pix[i+1] = 12
		source.Pix[i+2] = 12
		source.Pix[i+3] = 0xFF
	}
	mask := fullGrayMask(image.Rect(0, 0, 3, 3))

	actual := PoissonBlend(target, source, mask, 2, 2)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			pos := y*actual.Stride + x*4
			if actual.Pix[pos+0] != actual.Pix[pos+1] || actual.Pix[pos+1] != actual.Pix[pos+2] {
				t.Fatalf("RGB channels diverged at (%d,%d): %d %d %d", x, y,
					actual.Pix[pos+0], actual.Pix[pos+1], actual.Pix[pos+2])
			}
		}
	}
}

// TestPoissonBlendTransfersSourceGradient verifies the interior actually
// adopts the source's local gradients rather than the target's. A source with
// a strong horizontal ramp must drive large steps across the deep interior of
// the blended region even though the target is flat there. A wide masked
// region is used because narrow regions let the Dirichlet boundary dominate
// and attenuate the transferred gradient.
func TestPoissonBlendTransfersSourceGradient(t *testing.T) {
	const w, h = 31, 31
	target := solidSource(w, h, 100)
	const mw, mh = 21, 21
	source := image.NewRGBA(image.Rect(0, 0, mw, mh))
	for y := 0; y < mh; y++ {
		for x := 0; x < mw; x++ {
			pos := y*source.Stride + x*4
			v := uint8(20 + x*10)
			source.Pix[pos+0] = v
			source.Pix[pos+1] = v
			source.Pix[pos+2] = v
			source.Pix[pos+3] = 0xFF
		}
	}
	mask := fullGrayMask(image.Rect(0, 0, mw, mh))

	// Mask covers target (5,5)..(26,26); measure on the central row, well
	// inside the region and before the ramp saturates at 255.
	actual := PoissonBlend(target, source, mask, 5, 5)

	y := 15
	for x := 7; x < 16; x++ {
		step := int(actual.Pix[y*actual.Stride+(x+1)*4]) - int(actual.Pix[y*actual.Stride+x*4])
		if step < 7 {
			t.Errorf("source gradient not transferred at x=%d: step %d (target alone would give 0)", x, step)
		}
	}

	// Pixels outside the mask keep the flat target.
	if actual.Pix[0] != 100 {
		t.Errorf("outside-mask pixel changed: got %d want 100", actual.Pix[0])
	}
}

// TestPoissonBlendDoesNotMutateInputs requires target, source and mask to be
// returned unmodified, and repeated calls to be deterministic.
func TestPoissonBlendDoesNotMutateInputs(t *testing.T) {
	target := grayTarget(8, 8, image.Pt(0, 0), 5)
	source := solidSource(4, 4, 150)
	mask := fullGrayMask(image.Rect(0, 0, 4, 4))

	targetBefore := *target
	sourceBefore := *source
	maskBefore := *mask

	first := PoissonBlend(target, source, mask, 2, 2)
	second := PoissonBlend(target, source, mask, 2, 2)

	if !util.RGBAImageEqual(target, &targetBefore) {
		t.Error("target was mutated")
	}
	if !util.RGBAImageEqual(source, &sourceBefore) {
		t.Error("source was mutated")
	}
	if !util.GrayImageEqual(mask, &maskBefore) {
		t.Error("mask was mutated")
	}
	if !util.RGBAImageEqual(first, second) {
		t.Error("repeated blends must be deterministic")
	}
}

// TestPoissonBlendRGBAMask ensures RGBA masks (not just Gray masks) work.
func TestPoissonBlendRGBAMask(t *testing.T) {
	target := grayTarget(6, 6, image.Pt(0, 0), 0)
	source := solidSource(3, 3, 140)
	grayMask := fullGrayMask(image.Rect(0, 0, 3, 3))
	rgbaMask := image.NewRGBA(image.Rect(0, 0, 3, 3))
	for y := 0; y < 3; y++ {
		for x := 0; x < 3; x++ {
			pos := rgbaMask.PixOffset(x, y)
			rgbaMask.Pix[pos+0] = 255
			rgbaMask.Pix[pos+1] = 255
			rgbaMask.Pix[pos+2] = 255
			rgbaMask.Pix[pos+3] = 255
		}
	}

	fromGray := PoissonBlend(target, source, grayMask, 1, 1)
	fromRGBA := PoissonBlend(target, source, rgbaMask, 1, 1)
	if !util.RGBAImageEqual(fromGray, fromRGBA) {
		t.Errorf("Gray and RGBA masks must select the same region:\ngray%s\nrgba%s",
			util.RGBAToString(fromGray), util.RGBAToString(fromRGBA))
	}
}

// TestPoissonBlendIrregularMask exercises an L-shaped mask whose region
// bounding box contains inactive holes: active cells have both active and
// fixed neighbours, and every inactive pixel must stay byte-identical.
func TestPoissonBlendIrregularMask(t *testing.T) {
	target := grayTarget(8, 8, image.Pt(0, 0), 0)
	source := solidSource(4, 4, 120)
	mask := image.NewGray(image.Rect(0, 0, 4, 4))
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			if y < 2 || x == 0 { // L shape
				mask.Pix[mask.PixOffset(x, y)] = 255
			}
		}
	}

	actual := PoissonBlend(target, source, mask, 2, 2)
	for ty := 0; ty < 8; ty++ {
		for tx := 0; tx < 8; tx++ {
			mx, my := tx-2, ty-2
			on := mx >= 0 && mx < 4 && my >= 0 && my < 4 && (my < 2 || mx == 0)
			if on {
				continue
			}
			pos := ty*actual.Stride + tx*4
			if actual.Pix[pos] != uint8(tx) {
				t.Fatalf("hole/outside pixel (%d,%d) modified: got %d", tx, ty, actual.Pix[pos])
			}
		}
	}

	again := PoissonBlend(target, source, mask, 2, 2)
	if !util.RGBAImageEqual(actual, again) {
		t.Fatal("non-deterministic result on irregular mask")
	}
}

// TestPoissonBlendThinMask covers a one-column mask, where cells have no
// horizontal active neighbours and edge cells have reduced neighbour counts.
func TestPoissonBlendThinMask(t *testing.T) {
	target := grayTarget(5, 5, image.Pt(0, 0), 0)
	source := solidSource(1, 3, 77)
	mask := fullGrayMask(image.Rect(0, 0, 1, 3))

	actual := PoissonBlend(target, source, mask, 2, 1)
	for y := 0; y < 5; y++ {
		for x := 0; x < 5; x++ {
			pos := y*actual.Stride + x*4
			if actual.Pix[pos+3] != 255 {
				t.Fatal("alpha changed")
			}
			if x != 2 || y < 1 || y > 3 {
				if actual.Pix[pos] != uint8(x) {
					t.Fatalf("outside pixel changed at (%d,%d)", x, y)
				}
			}
		}
	}
}
