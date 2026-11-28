package effect

import (
	"image"
	"testing"

	"github.com/anthonynsimon/bild/convolution"
	"github.com/anthonynsimon/bild/util"
)

func TestRichardsonLucyZeroIterations(t *testing.T) {
	src := &image.RGBA{
		Rect:   image.Rect(0, 0, 3, 3),
		Stride: 3 * 4,
		Pix: []uint8{
			0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0x80, 0x70, 0x80, 0x90, 0xFF,
			0xA0, 0xB0, 0xC0, 0xFF, 0xD0, 0xE0, 0xF0, 0x40, 0x00, 0x11, 0x22, 0xFF,
			0x33, 0x44, 0x55, 0xFF, 0x66, 0x77, 0x88, 0xFF, 0x99, 0xAA, 0xBB, 0xC0,
		},
	}
	srcBackup := cloneRGBA(src)

	kernel := &convolution.Kernel{Matrix: []float64{
		1, 2, 1,
		2, 4, 2,
		1, 2, 1,
	}, Width: 3, Height: 3}

	actual := RichardsonLucy(src, kernel, 0)

	if !util.RGBAImageEqual(src, actual) {
		t.Errorf("expected zero iterations to return a copy of the source")
	}
	if !util.RGBAImageEqual(src, srcBackup) {
		t.Errorf("expected source image to be unmodified")
	}
}

func TestRichardsonLucyImpulseKernel(t *testing.T) {
	src := &image.RGBA{
		Rect:   image.Rect(0, 0, 3, 3),
		Stride: 3 * 4,
		Pix: []uint8{
			0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0x80, 0x70, 0x80, 0x90, 0xFF,
			0xA0, 0xB0, 0xC0, 0xFF, 0xD0, 0xE0, 0xF0, 0x40, 0x00, 0x11, 0x22, 0xFF,
			0x33, 0x44, 0x55, 0xFF, 0x66, 0x77, 0x88, 0xFF, 0x99, 0xAA, 0xBB, 0xC0,
		},
	}
	srcBackup := cloneRGBA(src)

	impulse := &convolution.Kernel{Matrix: []float64{
		0, 0, 0,
		0, 1, 0,
		0, 0, 0,
	}, Width: 3, Height: 3}

	actual := RichardsonLucy(src, impulse, 25)

	if !util.RGBAImageEqual(src, actual) {
		t.Errorf("expected impulse kernel to preserve the source image")
	}
	if !util.RGBAImageEqual(src, srcBackup) {
		t.Errorf("expected source image to be unmodified")
	}
}

func TestRichardsonLucyConstantImage(t *testing.T) {
	// A constant gray image convolved with a normalized blur kernel must
	// remain the same constant
	value := uint8(0x80)
	src := solidRGBA(5, 5, value, value, value, 0xFF)

	// Unnormalized kernel on purpose: normalization happens internally
	kernel := &convolution.Kernel{Matrix: []float64{
		1, 1, 1,
		1, 1, 1,
		1, 1, 1,
	}, Width: 3, Height: 3}

	expected := solidRGBA(5, 5, value, value, value, 0xFF)
	actual := RichardsonLucy(src, kernel, 15)

	if !util.RGBAImageEqual(expected, actual) {
		t.Errorf("expected constant image to remain constant, got %v", actual.Pix)
	}
}

func TestRichardsonLucyZeroImage(t *testing.T) {
	// Zero denominators must not produce NaN or garbage values
	src := solidRGBA(4, 4, 0, 0, 0, 0xFF)

	kernel := &convolution.Kernel{Matrix: []float64{
		1, 1, 1,
		1, 1, 1,
		1, 1, 1,
	}, Width: 3, Height: 3}

	expected := solidRGBA(4, 4, 0, 0, 0, 0xFF)
	actual := RichardsonLucy(src, kernel, 10)

	if !util.RGBAImageEqual(expected, actual) {
		t.Errorf("expected zero image to remain zero, got %v", actual.Pix)
	}
}

func TestRichardsonLucyZeroKernel(t *testing.T) {
	src := &image.RGBA{
		Rect:   image.Rect(0, 0, 2, 2),
		Stride: 2 * 4,
		Pix: []uint8{
			0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF,
			0x70, 0x80, 0x90, 0xFF, 0xA0, 0xB0, 0xC0, 0xFF,
		},
	}

	zero := &convolution.Kernel{Matrix: []float64{
		0, 0, 0,
		0, 0, 0,
		0, 0, 0,
	}, Width: 3, Height: 3}

	actual := RichardsonLucy(src, zero, 10)

	if !util.RGBAImageEqual(src, actual) {
		t.Errorf("expected zero kernel to return a copy of the source")
	}
}

func TestRichardsonLucyKernelNormalization(t *testing.T) {
	src := &image.RGBA{
		Rect:   image.Rect(0, 0, 3, 3),
		Stride: 3 * 4,
		Pix: []uint8{
			0x10, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF, 0x70, 0x80, 0x90, 0xFF,
			0xA0, 0xB0, 0xC0, 0xFF, 0xD0, 0xE0, 0xF0, 0xFF, 0x00, 0x11, 0x22, 0xFF,
			0x33, 0x44, 0x55, 0xFF, 0x66, 0x77, 0x88, 0xFF, 0x99, 0xAA, 0xBB, 0xFF,
		},
	}

	unnormalized := &convolution.Kernel{Matrix: []float64{
		2, 4, 2,
		4, 8, 4,
		2, 4, 2,
	}, Width: 3, Height: 3}

	normalized := &convolution.Kernel{Matrix: []float64{
		1.0 / 16, 2.0 / 16, 1.0 / 16,
		2.0 / 16, 4.0 / 16, 2.0 / 16,
		1.0 / 16, 2.0 / 16, 1.0 / 16,
	}, Width: 3, Height: 3}

	a := RichardsonLucy(src, unnormalized, 10)
	b := RichardsonLucy(src, normalized, 10)

	if !util.RGBAImageApproxEqual(a, b, 1) {
		t.Errorf("expected unnormalized and normalized kernels to produce matching results")
	}
}

func TestRichardsonLucyAlphaPreserved(t *testing.T) {
	src := &image.RGBA{
		Rect:   image.Rect(0, 0, 3, 3),
		Stride: 3 * 4,
		Pix: []uint8{
			0x10, 0x20, 0x30, 0x00, 0x40, 0x50, 0x60, 0x40, 0x70, 0x80, 0x90, 0x80,
			0xA0, 0xB0, 0xC0, 0xC0, 0xD0, 0xE0, 0xF0, 0xFF, 0x00, 0x11, 0x22, 0x33,
			0x33, 0x44, 0x55, 0x77, 0x66, 0x77, 0x88, 0xAA, 0x99, 0xAA, 0xBB, 0xEE,
		},
	}

	kernel := &convolution.Kernel{Matrix: []float64{
		1, 2, 1,
		2, 4, 2,
		2, 4, 2,
	}, Width: 3, Height: 3}

	actual := RichardsonLucy(src, kernel, 10)

	for i := 3; i < len(src.Pix); i += 4 {
		if actual.Pix[i] != src.Pix[i] {
			t.Fatalf("expected alpha to be preserved at pix %d: expected 0x%X actual 0x%X", i, src.Pix[i], actual.Pix[i])
		}
	}
}

func TestRichardsonLucySynthetic(t *testing.T) {
	// Known synthetic sample: a bright square on a dark background,
	// blurred with a normalized 3x3 box kernel
	w, h := 16, 16
	sharp := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			pos := y*sharp.Stride + x*4
			v := uint8(0x40)
			if x >= 5 && x <= 10 && y >= 5 && y <= 10 {
				v = 0xC0
			}
			sharp.Pix[pos+0] = v
			sharp.Pix[pos+1] = v
			sharp.Pix[pos+2] = v
			sharp.Pix[pos+3] = 0xFF
		}
	}

	box := &convolution.Kernel{Matrix: []float64{
		1, 1, 1,
		1, 1, 1,
		1, 1, 1,
	}, Width: 3, Height: 3}

	blurred := convolution.Convolve(sharp, box.Normalized(), &convolution.Options{KeepAlpha: true})

	recovered := RichardsonLucy(blurred, box, 200)

	// The recovered image should approximate the original sharp image
	if !util.RGBAImageApproxEqual(sharp, recovered, 8) {
		t.Errorf("expected recovered image to approximate the original sharp image")
	}

	// Re-blurring the recovered image should reproduce the blurred input
	reblurred := convolution.Convolve(recovered, box.Normalized(), &convolution.Options{KeepAlpha: true})
	if !util.RGBAImageApproxEqual(blurred, reblurred, 3) {
		t.Errorf("expected re-blurred result to approximate the blurred input")
	}
}

func solidRGBA(w, h int, r, g, b, a uint8) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i+0] = r
		img.Pix[i+1] = g
		img.Pix[i+2] = b
		img.Pix[i+3] = a
	}
	return img
}

func cloneRGBA(src *image.RGBA) *image.RGBA {
	dst := image.NewRGBA(src.Rect)
	copy(dst.Pix, src.Pix)
	return dst
}
