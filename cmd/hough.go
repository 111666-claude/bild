package cmd

import (
	"fmt"
	"math"

	"github.com/anthonynsimon/bild/hough"
	"github.com/anthonynsimon/bild/imgio"
	"github.com/spf13/cobra"
)

func lines() *cobra.Command {
	var (
		threshold         int
		thetaStepDegrees  float64
		rhoStep           float64
		angleTolDegrees   float64
		distanceTolerance float64
	)

	var cmd = &cobra.Command{
		Use:     "lines",
		Short:   "detect straight lines on a grayscale edge image",
		Args:    cobra.ExactArgs(2),
		Example: "hough lines --threshold 80 edges.png lines.png",
		Run: func(cmd *cobra.Command, args []string) {
			fin := args[0]
			fout := args[1]

			in, err := imgio.Open(fin)
			exitIfNotNil(err)

			detected, err := hough.Lines(in, &hough.Options{
				Threshold:         threshold,
				ThetaStep:         thetaStepDegrees * math.Pi / 180.0,
				RhoStep:           rhoStep,
				AngleTolerance:    angleTolDegrees * math.Pi / 180.0,
				DistanceTolerance: distanceTolerance,
			})
			exitIfNotNil(err)

			// Report the ordered segments and their confidence on stdout.
			for i, l := range detected {
				fmt.Printf(
					"line %d: theta=%.4f rad rho=%.4f px votes=%d confidence=%.4f start=%v end=%v\n",
					i, l.Theta, l.Rho, l.Votes, l.Confidence, l.Start, l.End,
				)
			}

			result := hough.Render(in, detected, nil)
			encoder := resolveEncoder(fout, imgio.PNGEncoder())
			exitIfNotNil(imgio.Save(fout, result, encoder))
		},
	}

	cmd.Flags().IntVarP(&threshold, "threshold", "t", hough.DefaultThreshold, "minimum accumulator votes for a line")
	cmd.Flags().Float64VarP(&thetaStepDegrees, "theta-step", "a", 1.0, "angular resolution in degrees")
	cmd.Flags().Float64VarP(&rhoStep, "rho-step", "r", hough.DefaultRhoStep, "distance resolution in pixels")
	cmd.Flags().Float64VarP(&angleTolDegrees, "angle-tolerance", "g", 10.0, "max normal-angle difference in degrees for duplicate suppression")
	cmd.Flags().Float64VarP(&distanceTolerance, "distance-tolerance", "d", hough.DefaultDistanceTolerance, "max distance difference in pixels for duplicate suppression")

	return cmd
}

func createHough() *cobra.Command {
	var cmd = &cobra.Command{
		Use:   "hough",
		Short: "detect geometric primitives on edge images",
	}

	cmd.AddCommand(lines())

	return cmd
}
