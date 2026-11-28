package effect

import (
	"image"

	"github.com/anthonynsimon/bild/clone"
	"github.com/anthonynsimon/bild/convolution"
	"github.com/anthonynsimon/bild/math/f64"
	"github.com/anthonynsimon/bild/parallel"
)

// RichardsonLucy returns a deconvolved copy of the image using the
// Richardson–Lucy algorithm with the provided point spread function (PSF)
// as the convolution kernel. Parameter iterations corresponds to the number
// of refinement iterations to be applied; more iterations recover more
// detail at the cost of processing time and noise amplification.
//
// The kernel is normalized internally (negative values are clamped to zero),
// so it doesn't need to sum to one. If the kernel contains no positive
// values or iterations is less than one, a copy of the source image is
// returned unchanged.
//
// The RGB channels are deconvolved independently while the alpha channel is
// kept from the source image. Out-of-bounds samples are taken from the
// closest edge pixel. The source image and the kernel are not modified.
func RichardsonLucy(img image.Image, k convolution.Matrix, iterations int) *image.RGBA {
	src := clone.AsRGBA(img)
	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()

	if bounds.Empty() {
		return image.NewRGBA(bounds)
	}

	kernel, kw, kh := normalizedPSF(k)
	if iterations < 1 || kernel == nil {
		return src
	}

	size := w * h

	// Observed channels and per-channel estimates, starting from the observed image
	obs := make([][]float64, 3)
	est := make([][]float64, 3)
	for c := 0; c < 3; c++ {
		obs[c] = make([]float64, size)
		est[c] = make([]float64, size)
	}
	parallel.Line(h, func(start, end int) {
		for y := start; y < end; y++ {
			for x := 0; x < w; x++ {
				pos := y*src.Stride + x*4
				i := y*w + x
				obs[0][i] = float64(src.Pix[pos+0])
				obs[1][i] = float64(src.Pix[pos+1])
				obs[2][i] = float64(src.Pix[pos+2])
			}
		}
	})
	for c := 0; c < 3; c++ {
		copy(est[c], obs[c])
	}

	// The adjoint of the PSF (rotated 180 degrees) for the correction step
	flipped := make([]float64, len(kernel))
	for ky := 0; ky < kh; ky++ {
		for kx := 0; kx < kw; kx++ {
			flipped[(kh-1-ky)*kw+(kw-1-kx)] = kernel[ky*kw+kx]
		}
	}

	reblur := make([]float64, size)
	ratio := make([]float64, size)
	correction := make([]float64, size)

	for i := 0; i < iterations; i++ {
		for c := 0; c < 3; c++ {
			convolvePlane(reblur, est[c], w, h, kernel, kw, kh)

			for j := 0; j < size; j++ {
				d := reblur[j]
				if d > 0 {
					ratio[j] = obs[c][j] / d
				} else {
					// Zero denominator: no information to correct with
					ratio[j] = 0
				}
			}

			convolvePlane(correction, ratio, w, h, flipped, kw, kh)

			for j := 0; j < size; j++ {
				est[c][j] *= correction[j]
			}
		}
	}

	dst := image.NewRGBA(bounds)
	parallel.Line(h, func(start, end int) {
		for y := start; y < end; y++ {
			for x := 0; x < w; x++ {
				pos := y*dst.Stride + x*4
				i := y*w + x
				dst.Pix[pos+0] = uint8(f64.Clamp(est[0][i]+0.5, 0, 255))
				dst.Pix[pos+1] = uint8(f64.Clamp(est[1][i]+0.5, 0, 255))
				dst.Pix[pos+2] = uint8(f64.Clamp(est[2][i]+0.5, 0, 255))
				dst.Pix[pos+3] = src.Pix[pos+3]
			}
		}
	})

	return dst
}

// normalizedPSF returns a copy of the kernel values clamped to non-negative
// and normalized to sum to one, along with the kernel dimensions.
// It returns nil if the kernel is empty or has no positive values.
func normalizedPSF(k convolution.Matrix) ([]float64, int, int) {
	kw := k.MaxX()
	kh := k.MaxY()
	if kw < 1 || kh < 1 {
		return nil, 0, 0
	}

	kernel := make([]float64, kw*kh)
	var sum float64
	for ky := 0; ky < kh; ky++ {
		for kx := 0; kx < kw; kx++ {
			v := k.At(kx, ky)
			if v < 0 {
				v = 0
			}
			kernel[ky*kw+kx] = v
			sum += v
		}
	}

	if sum <= 0 {
		return nil, 0, 0
	}

	for i := range kernel {
		kernel[i] /= sum
	}

	return kernel, kw, kh
}

// convolvePlane convolves the src plane with the kernel and stores the result
// in dst. Out-of-bounds samples are taken from the closest edge pixel.
func convolvePlane(dst, src []float64, w, h int, k []float64, kw, kh int) {
	rx := kw / 2
	ry := kh / 2

	parallel.Line(h, func(start, end int) {
		for y := start; y < end; y++ {
			for x := 0; x < w; x++ {
				var sum float64
				for ky := 0; ky < kh; ky++ {
					iy := y + ky - ry
					if iy < 0 {
						iy = 0
					} else if iy >= h {
						iy = h - 1
					}

					krow := ky * kw
					irow := iy * w
					for kx := 0; kx < kw; kx++ {
						ix := x + kx - rx
						if ix < 0 {
							ix = 0
						} else if ix >= w {
							ix = w - 1
						}

						sum += src[irow+ix] * k[krow+kx]
					}
				}
				dst[y*w+x] = sum
			}
		}
	})
}
