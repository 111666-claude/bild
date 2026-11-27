package hough

import (
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/anthonynsimon/bild/effect"
	"github.com/anthonynsimon/bild/segment"
)

const (
	eps    = 1e-9
	degree = math.Pi / 180.0
)

// grayImage builds an image.Gray of the given size with the supplied set of
// white (edge) pixel coordinates.
func grayImage(w, h int, edgePoints ...image.Point) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, w, h))
	for _, p := range edgePoints {
		img.SetGray(p.X, p.Y, color.Gray{Y: 255})
	}
	return img
}

// verticalLine returns every point of the vertical column x in [y0, y1).
func verticalLine(x, y0, y1 int) []image.Point {
	pts := make([]image.Point, 0, y1-y0)
	for y := y0; y < y1; y++ {
		pts = append(pts, image.Pt(x, y))
	}
	return pts
}

func approxEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestLinesVerticalThreePoints(t *testing.T) {
	// A 3x3 image with the three bright points of column x=1.
	img := grayImage(3, 3,
		image.Pt(1, 0),
		image.Pt(1, 1),
		image.Pt(1, 2),
	)

	// On a tiny 3x3 image, quantization spreads one line's votes over a wide
	// angular band, so allow a generous angle tolerance for this synthetic case.
	lines, err := Lines(img, &Options{
		Threshold:      3,
		AngleTolerance: 15 * degree,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(lines) != 1 {
		t.Fatalf("expected exactly one line, got %d: %+v", len(lines), lines)
	}

	line := lines[0]
	if !approxEqual(line.Theta, 0.0, eps) {
		t.Errorf("expected normal angle 0, got %v", line.Theta)
	}
	if !approxEqual(line.Rho, 1.0, eps) {
		t.Errorf("expected distance 1, got %v", line.Rho)
	}
	if line.Votes != 3 {
		t.Errorf("expected 3 votes, got %d", line.Votes)
	}
	if !approxEqual(line.Confidence, 1.0, eps) {
		t.Errorf("expected confidence 1.0, got %v", line.Confidence)
	}
	if line.Start != (image.Pt(1, 0)) || line.End != (image.Pt(1, 2)) {
		t.Errorf("expected segment (1,0)-(1,2), got %v-%v", line.Start, line.End)
	}
}

func TestLinesHorizontal(t *testing.T) {
	// A horizontal line on row y=2 of a 5x4 image.
	img := grayImage(5, 4,
		image.Pt(0, 2), image.Pt(1, 2), image.Pt(2, 2),
		image.Pt(3, 2), image.Pt(4, 2),
	)

	lines, err := Lines(img, &Options{
		Threshold:      5,
		AngleTolerance: 15 * degree,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(lines) != 1 {
		t.Fatalf("expected exactly one line, got %d: %+v", len(lines), lines)
	}

	line := lines[0]
	// Horizontal line: normal points down, theta = pi/2, rho = y.
	if !approxEqual(line.Theta, math.Pi/2, 15*degree) {
		t.Errorf("expected normal angle around pi/2, got %v", line.Theta)
	}
	if !approxEqual(line.Rho, 2.0, eps) {
		t.Errorf("expected distance 2, got %v", line.Rho)
	}
	if line.Start != (image.Pt(0, 2)) || line.End != (image.Pt(4, 2)) {
		t.Errorf("expected segment (0,2)-(4,2), got %v-%v", line.Start, line.End)
	}
}

func TestLinesDiagonal(t *testing.T) {
	// The main diagonal of a 4x4 image: points where x == y.
	img := grayImage(4, 4,
		image.Pt(0, 0), image.Pt(1, 1), image.Pt(2, 2), image.Pt(3, 3),
	)

	lines, err := Lines(img, &Options{
		Threshold:      4,
		AngleTolerance: 15 * degree,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(lines) != 1 {
		t.Fatalf("expected exactly one line, got %d: %+v", len(lines), lines)
	}

	line := lines[0]
	// x*cos(theta) + y*sin(theta) = 0 with theta around 135 degrees, i.e. -x + y = 0.
	if !approxEqual(line.Theta, 3*math.Pi/4, 15*degree) {
		t.Errorf("expected normal angle around 3pi/4, got %v", line.Theta)
	}
	if !approxEqual(line.Rho, 0.0, 1.0) {
		t.Errorf("expected distance around 0, got %v", line.Rho)
	}
	// On a 4x4 image the clipped endpoint may round to a neighboring pixel.
	if line.Start != (image.Pt(0, 0)) {
		t.Errorf("expected segment to start at (0,0), got %v", line.Start)
	}
	if math.Abs(float64(line.End.X-3)) > 1 || math.Abs(float64(line.End.Y-3)) > 1 {
		t.Errorf("expected segment to end near (3,3), got %v", line.End)
	}
}

func TestLinesNonZeroBounds(t *testing.T) {
	// An image whose bounds do not start at the origin. Coordinates must be
	// interpreted in image space and rho measured from the bounds minimum.
	img := image.NewGray(image.Rect(2, 4, 6, 14))
	for y := 4; y < 14; y++ {
		img.SetGray(3, y, color.Gray{Y: 255})
	}

	lines, err := Lines(img, &Options{Threshold: 9})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(lines) != 1 {
		t.Fatalf("expected exactly one line, got %d: %+v", len(lines), lines)
	}

	line := lines[0]
	if !approxEqual(line.Theta, 0.0, eps) {
		t.Errorf("expected normal angle 0, got %v", line.Theta)
	}
	// rho is relative to the bounds minimum (2, 4), so x=3 is rho=1.
	if !approxEqual(line.Rho, 1.0, eps) {
		t.Errorf("expected distance 1, got %v", line.Rho)
	}
	if line.Start != (image.Pt(3, 4)) || line.End != (image.Pt(3, 13)) {
		t.Errorf("expected segment (3,4)-(3,13), got %v-%v", line.Start, line.End)
	}
}

func TestLinesWideStrokeReportedOnce(t *testing.T) {
	// A three-pixel-wide, tall vertical stroke must collapse into a single line.
	img := image.NewGray(image.Rect(0, 0, 9, 20))
	for y := 0; y < 20; y++ {
		for _, x := range []int{3, 4, 5} {
			img.SetGray(x, y, color.Gray{Y: 255})
		}
	}

	// The tolerances span the stroke's full angular and rho spread, including
	// the mirrored parameterization of the same line across the 0/pi seam.
	lines, err := Lines(img, &Options{
		Threshold:         15,
		AngleTolerance:    20 * degree,
		DistanceTolerance: 7.0,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(lines) != 1 {
		t.Fatalf("wide stroke should produce a single line, got %d: %+v", len(lines), lines)
	}
	if !approxEqual(lines[0].Theta, 0.0, 15*degree) {
		t.Errorf("expected normal angle around 0, got %v", lines[0].Theta)
	}
	// The surviving peak sits within the stroke's rho range; what matters is
	// that the adjacent bins collapse into one report.
	if lines[0].Rho < 3-eps || lines[0].Rho > 5+eps {
		t.Errorf("expected distance within the stroke range [3,5], got %v", lines[0].Rho)
	}
}

func TestLinesAdjacentPeaksMerged(t *testing.T) {
	// Two parallel vertical lines one pixel apart are adjacent peaks in the
	// accumulator and must be merged with a matching distance tolerance.
	img := image.NewGray(image.Rect(0, 0, 6, 20))
	for y := 0; y < 20; y++ {
		img.SetGray(2, y, color.Gray{Y: 255})
		img.SetGray(3, y, color.Gray{Y: 255})
	}

	lines, err := Lines(img, &Options{
		Threshold:         15,
		AngleTolerance:    15 * degree,
		DistanceTolerance: 2.5,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(lines) != 1 {
		t.Fatalf("adjacent peaks should merge into one line, got %d: %+v", len(lines), lines)
	}
	if !approxEqual(lines[0].Theta, 0.0, 15*degree) {
		t.Errorf("expected normal angle around 0, got %v", lines[0].Theta)
	}
}

func TestLinesDistinctLinesKept(t *testing.T) {
	// Two well separated vertical lines must both be reported, and the
	// stronger line comes first.
	img := image.NewGray(image.Rect(0, 0, 16, 20))
	for y := 0; y < 20; y++ {
		img.SetGray(2, y, color.Gray{Y: 255}) // 20 votes
	}
	for y := 2; y < 17; y++ {
		img.SetGray(12, y, color.Gray{Y: 255}) // 15 votes
	}

	lines, err := Lines(img, &Options{Threshold: 14})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(lines) != 2 {
		t.Fatalf("expected two lines, got %d: %+v", len(lines), lines)
	}
	if !approxEqual(lines[0].Rho, 2.0, eps) || !approxEqual(lines[1].Rho, 12.0, eps) {
		t.Errorf("expected ordering rho=2 then rho=12, got %v then %v", lines[0].Rho, lines[1].Rho)
	}
	if lines[0].Votes <= lines[1].Votes {
		t.Errorf("expected descending vote order, got %d then %d", lines[0].Votes, lines[1].Votes)
	}
}

func TestLinesStableOrdering(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 16, 20))
	for y := 0; y < 20; y++ {
		img.SetGray(2, y, color.Gray{Y: 255})
		img.SetGray(12, y, color.Gray{Y: 255})
	}

	opts := &Options{Threshold: 14}
	first, err := Lines(img, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	second, err := Lines(img, opts)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(first) != len(second) {
		t.Fatalf("inconsistent result lengths: %d vs %d", len(first), len(second))
	}
	for i := range first {
		if first[i] != second[i] {
			t.Errorf("ordering not stable at index %d: %+v vs %+v", i, first[i], second[i])
		}
	}
}

func TestLinesEmptyAndBlack(t *testing.T) {
	cases := []struct {
		desc string
		img  image.Image
	}{
		{"empty bounds", image.NewGray(image.Rect(0, 0, 0, 0))},
		{"all black", image.NewGray(image.Rect(0, 0, 4, 4))},
	}

	for _, c := range cases {
		lines, err := Lines(c.img, &Options{Threshold: 1})
		if err != nil {
			t.Errorf("%s: unexpected error: %v", c.desc, err)
		}
		if len(lines) != 0 {
			t.Errorf("%s: expected no lines, got %d", c.desc, len(lines))
		}
	}
}

func TestLinesInvalidInputs(t *testing.T) {
	img := grayImage(3, 3, image.Pt(1, 1))

	cases := []struct {
		desc string
		img  image.Image
		opts *Options
		err  error
	}{
		{"nil image", nil, DefaultOptions(), ErrNilImage},
		{"zero threshold", img, &Options{Threshold: 0, ThetaStep: 1, RhoStep: 1}, ErrThreshold},
		{"negative threshold", img, &Options{Threshold: -1, ThetaStep: 1, RhoStep: 1}, ErrThreshold},
		{"theta step above pi", img, &Options{Threshold: 1, ThetaStep: 4, RhoStep: 1}, ErrThetaStep},
		{"negative theta step", img, &Options{Threshold: 1, ThetaStep: -1, RhoStep: 1}, ErrThetaStep},
		{"negative rho step", img, &Options{Threshold: 1, ThetaStep: 1, RhoStep: -1}, ErrRhoStep},
		{"negative angle tolerance", img, &Options{
			Threshold: 1, ThetaStep: 1, RhoStep: 1, AngleTolerance: -1,
		}, ErrNeighborhood},
		{"negative distance tolerance", img, &Options{
			Threshold: 1, ThetaStep: 1, RhoStep: 1, DistanceTolerance: -1,
		}, ErrNeighborhood},
	}

	for _, c := range cases {
		_, err := Lines(c.img, c.opts)
		if err != c.err {
			t.Errorf("%s: expected error %v, got %v", c.desc, c.err, err)
		}
	}
}

func TestLinesZeroValuesFallBackToDefaults(t *testing.T) {
	// Explicitly zeroed resolution and tolerance fields are replaced by
	// their defaults rather than rejected.
	img := image.NewGray(image.Rect(0, 0, 3, 100))
	for _, p := range verticalLine(1, 0, 100) {
		img.SetGray(p.X, p.Y, color.Gray{Y: 255})
	}
	lines, err := Lines(img, &Options{Threshold: 80})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(lines) != 1 {
		t.Fatalf("expected one line, got %d: %+v", len(lines), lines)
	}
	if !approxEqual(lines[0].Theta, 0.0, eps) || !approxEqual(lines[0].Rho, 1.0, eps) {
		t.Errorf("unexpected line: %+v", lines[0])
	}
}

func TestLinesDefaultOptions(t *testing.T) {
	// The default threshold is DefaultThreshold (80), so feed it a line with
	// enough supporting pixels to pass.
	img := image.NewGray(image.Rect(0, 0, 3, 100))
	for _, p := range verticalLine(1, 0, 100) {
		img.SetGray(p.X, p.Y, color.Gray{Y: 255})
	}

	// A nil options pointer must fall back to the documented defaults.
	lines, err := Lines(img, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(lines) != 1 {
		t.Fatalf("expected one line with default options, got %d: %+v", len(lines), lines)
	}
	if !approxEqual(lines[0].Theta, 0.0, eps) || !approxEqual(lines[0].Rho, 1.0, eps) {
		t.Errorf("unexpected line: %+v", lines[0])
	}
	if lines[0].Votes != 100 || !approxEqual(lines[0].Confidence, 1.0, eps) {
		t.Errorf("unexpected votes/confidence: %+v", lines[0])
	}
}

func TestLinesAcceptsRGBAEdgeMap(t *testing.T) {
	// The Sobel output is an *image.RGBA; make sure it is consumed directly.
	img := image.NewRGBA(image.Rect(0, 0, 3, 20))
	for y := 0; y < 20; y++ {
		img.Set(1, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
	}

	lines, err := Lines(img, &Options{Threshold: 15})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(lines) != 1 {
		t.Fatalf("expected one line, got %d", len(lines))
	}
	if !approxEqual(lines[0].Rho, 1.0, eps) {
		t.Errorf("expected rho 1, got %v", lines[0].Rho)
	}
}

func TestRender(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 5, 20))
	for y := 0; y < 20; y++ {
		img.SetGray(2, y, color.Gray{Y: 255})
	}
	lines, err := Lines(img, &Options{Threshold: 15})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	rendered := Render(img, lines, color.RGBA{R: 255, A: 255})
	if rendered.Bounds() != img.Bounds() {
		t.Fatalf("rendered bounds changed: %v", rendered.Bounds())
	}
	for y := 0; y < 20; y++ {
		if r := rendered.RGBAAt(2, y).R; r != 255 {
			t.Errorf("expected painted red pixel at (2,%d), got R=%d", y, r)
		}
	}

	// Rendering no lines leaves the source pixels untouched.
	plain := Render(img, nil, nil)
	grayAt := img.GrayAt(0, 0)
	if c := plain.RGBAAt(0, 0); c.R != grayAt.Y || c.G != grayAt.Y || c.B != grayAt.Y || c.A != 255 {
		t.Errorf("render with no lines should preserve the source image, got %v", c)
	}
}

// TestLinesFromSobelPipeline exercises the full documented workflow:
// Sobel emphasizes the edges, Threshold binarizes them, Lines recovers the
// straight border segments of a filled rectangle.
func TestLinesFromSobelPipeline(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 80, 60))
	for y := 15; y < 45; y++ {
		for x := 20; x < 60; x++ {
			img.Set(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
		}
	}

	edges := effect.Sobel(img)
	bin := segment.Threshold(edges, 64)

	lines, err := Lines(bin, &Options{Threshold: 20})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(lines) == 0 {
		t.Fatal("expected the rectangle borders to produce lines")
	}

	var hasVertical, hasHorizontal bool
	for _, l := range lines {
		switch {
		case approxEqual(math.Abs(math.Sin(l.Theta)), 1.0, 0.2):
			hasHorizontal = true
		case approxEqual(math.Abs(math.Cos(l.Theta)), 1.0, 0.2):
			hasVertical = true
		}
	}
	if !hasVertical || !hasHorizontal {
		t.Errorf("expected both vertical and horizontal border lines, got %+v", lines)
	}
}
