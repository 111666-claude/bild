package cmd

import (
	"fmt"
	"image"

	"github.com/anthonynsimon/bild/blend"
	"github.com/anthonynsimon/bild/imgio"
	"github.com/spf13/cobra"
)

func buildBlendModeCommand(name string) *cobra.Command {
	var strength float64

	var cmd = &cobra.Command{
		Use:     name,
		Args:    cobra.ExactArgs(3),
		Example: fmt.Sprintf("%s --strength 0.5 input1.jpg input2.jpg output.jpg", name),
		Run: func(cmd *cobra.Command, args []string) {
			fin1 := args[0]
			fin2 := args[1]
			fout := args[2]

			apply2(fin1, fin2, fout, func(img1, img2 image.Image) (image.Image, error) {
				switch name {
				case "add":
					return blend.Opacity(img1, blend.Add(img1, img2), strength), nil
				case "colorburn":
					return blend.Opacity(img1, blend.ColorBurn(img1, img2), strength), nil
				case "colordodge":
					return blend.Opacity(img1, blend.ColorDodge(img1, img2), strength), nil
				case "darken":
					return blend.Opacity(img1, blend.Darken(img1, img2), strength), nil
				case "difference":
					return blend.Opacity(img1, blend.Difference(img1, img2), strength), nil
				case "divide":
					return blend.Opacity(img1, blend.Divide(img1, img2), strength), nil
				case "exclusion":
					return blend.Opacity(img1, blend.Exclusion(img1, img2), strength), nil
				case "lighten":
					return blend.Opacity(img1, blend.Lighten(img1, img2), strength), nil
				case "linearburn":
					return blend.Opacity(img1, blend.LinearBurn(img1, img2), strength), nil
				case "linearLight":
					return blend.Opacity(img1, blend.LinearLight(img1, img2), strength), nil
				case "multiply":
					return blend.Opacity(img1, blend.Multiply(img1, img2), strength), nil
				case "normal":
					return blend.Opacity(img1, blend.Normal(img1, img2), strength), nil
				case "opacity":
					return blend.Opacity(img1, img2, strength), nil
				case "overlay":
					return blend.Opacity(img1, blend.Overlay(img1, img2), strength), nil
				case "screen":
					return blend.Opacity(img1, blend.Screen(img1, img2), strength), nil
				case "softlight":
					return blend.Opacity(img1, blend.SoftLight(img1, img2), strength), nil
				case "subtract":
					return blend.Opacity(img1, blend.Subtract(img1, img2), strength), nil
				}
				return blend.Opacity(img1, blend.Add(img1, img2), strength), nil
			})
		},
	}

	cmd.Flags().Float64VarP(&strength, "strength", "s", 1.0, "blend mode strength")

	return cmd
}

func createBlend() *cobra.Command {
	blendCmd := &cobra.Command{
		Use:   "blend",
		Short: "blend two images together",
	}

	blendCmd.AddCommand(buildBlendModeCommand("add"))
	blendCmd.AddCommand(buildBlendModeCommand("colorburn"))
	blendCmd.AddCommand(buildBlendModeCommand("colordodge"))
	blendCmd.AddCommand(buildBlendModeCommand("darken"))
	blendCmd.AddCommand(buildBlendModeCommand("difference"))
	blendCmd.AddCommand(buildBlendModeCommand("divide"))
	blendCmd.AddCommand(buildBlendModeCommand("exclusion"))
	blendCmd.AddCommand(buildBlendModeCommand("lighten"))
	blendCmd.AddCommand(buildBlendModeCommand("linearburn"))
	blendCmd.AddCommand(buildBlendModeCommand("linearLight"))
	blendCmd.AddCommand(buildBlendModeCommand("multiply"))
	blendCmd.AddCommand(buildBlendModeCommand("normal"))
	blendCmd.AddCommand(buildBlendModeCommand("opacity"))
	blendCmd.AddCommand(buildBlendModeCommand("overlay"))
	blendCmd.AddCommand(buildBlendModeCommand("screen"))
	blendCmd.AddCommand(buildBlendModeCommand("softlight"))
	blendCmd.AddCommand(buildBlendModeCommand("subtract"))
	blendCmd.AddCommand(buildPoissonCommand())

	return blendCmd
}

func buildPoissonCommand() *cobra.Command {
	var dx, dy int

	var cmd = &cobra.Command{
		Use:     "poisson",
		Args:    cobra.ExactArgs(4),
		Example: "blend poisson --dx 120 --dy 80 target.png source.png mask.png output.png",
		Short:   "seamlessly blend a masked source image into a target using Poisson gradient blending",
		Long: "Poisson blends the source image into the target image at the given offset. " +
			"The binary mask shares the source's coordinate system and selects the blended " +
			"pixels: non-zero mask pixels are blended, every other pixel is copied verbatim " +
			"from the target. Inside the mask the source's local gradients are preserved while " +
			"the boundary is anchored to the target pixels, avoiding the color seam of alpha " +
			"blending. The target, source and mask files are never modified.",
		Run: func(cmd *cobra.Command, args []string) {
			ftarget, fsource, fmask, fout := args[0], args[1], args[2], args[3]

			target, err := imgio.Open(ftarget)
			exitIfNotNil(err)

			source, err := imgio.Open(fsource)
			exitIfNotNil(err)

			mask, err := imgio.Open(fmask)
			exitIfNotNil(err)

			result := blend.PoissonBlend(target, source, mask, dx, dy)

			encoder := resolveEncoder(fout, imgio.PNGEncoder())
			exitIfNotNil(imgio.Save(fout, result, encoder))
		},
	}

	cmd.Flags().IntVar(&dx, "dx", 0, "horizontal offset of the source and mask on the target (positive moves right)")
	cmd.Flags().IntVar(&dy, "dy", 0, "vertical offset of the source and mask on the target (positive moves down)")

	return cmd
}
