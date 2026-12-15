# Why did two opposite LEDs acquire a 35-fold gain difference?

**The camera sees an angular pattern that changes across the field. The saved reconstruction predicts the contrast of the two images in the wrong order before it applies gains.** The fitted scalar for each LED compensates for that error. Its value is unreliable as a measurement of delivered power.

## The source frames

![Opposite source frames and measured ratio](opposite.png)

I read the [July 28 source study](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9) directly. I excluded ring 3 and its dark frame. The remaining 129 illuminated frames and six dark frames are 1,232 × 1,232 raw BGGR mosaics. I used the two green sites per Bayer tile, verified the six low bits were zero and divided by 64 for 10-bit sensor counts. I subtracted the mean matching-exposure dark image in signed floating point. No green site reached the maximum code. All raw green sites within the crop matched the archived split 0 input after undoing normalization to within 0.000041 counts.

The pair was acquired 7.358 s apart with the same 24 ms exposure, analog gain 5, nominal 525 nm light and the same dark reference. The LED positions are (−9.192, −9.192) and (+9.192, +9.192) mm at a height of 62.5 mm. The raw means within the reconstruction window are 68.68 and 85.90 counts. The common dark level there is 64.45 counts. The two Bayer green sublattices separately give 5.07× and 5.05× for the ratio after dark subtraction.

| Window | LED 04-03 | LED 04-15 | 15 divided by 03 |
|---|---:|---:|---:|
| Top left | 2.92 | 233.20 | 79.95 |
| Reconstruction crop | 4.24 | 21.45 | 5.06 |
| Center | 4.15 | 9.57 | 2.31 |
| Bottom right | 17.67 | 4.15 | 0.235 |

Each row compares exactly the same 224 × 224 sensor pixels under both lights. The crop spans x = 400…623 and y = 248…471. Windows at different locations include different features of the chart. To check that the reversal extends to regions of high transmission, I also restricted the analysis to 28 × 28 tiles where the central illumination exceeded 140 dark-subtracted counts. These are a brightness-based subset, not a physical blank reference. For this pair the median difference 15 minus 03 was +14.67 counts on one side and −1.92 on the other, using the six-bin separation criterion below. The panels show a Gaussian-smoothed image for legibility with an identical asinh display mapping. The reported means and tile comparisons use unsmoothed signed data.

[Per-exposure data](tables/captures.csv) · [Window means](tables/regions.csv) · [Individual pairs](tables/pairs.csv)

## What predicts the bright side?

In a focused region of the image, the illumination wavevector sets how far the direct beam lands from the center of the objective's aperture. A field-dependent phase slope shifts that landing point. A nominally symmetric pair can then pass very different portions of the scattered light. Stronger low-angle scattering makes the closer member a plausible candidate to give the brighter image. This is a directional prediction, with no estimate of illumination power or chart pattern.

I used **two checks**.

1. **Within the crop**, I used only ring 2 to estimate a common displacement of (−5, −4) Fourier bins from the bright-field spectral arcs. A bin means one cycle per 224 sensor pixels. With this displacement, the nominally equidistant 04-03 and 04-15 move from 36.0 each to 42.4 and 29.7 bins from center. The inferred pupil radius is approximately 25.5 bins. Both direct beams remain outside at crop center. This places 04-15 much closer to the edge. Across all three dark-field rings the closer member was brighter in 50 of 54 opposite pairs.
2. **Across the field**, I independently reproduced the [earlier bright-field survey](../imaged-reference-test/README.md) from the raw frames. I used rings 1 and 2 from split 0's training views at 21 locations disjoint from the crop. I used the existing analysis convention for the sign of the arcs. The common offset at (x,y) is (−3.446, 0.065) + 0.016462 × (x−616, y−616) in bins. At each tile I compared the two distances ‖k + offset‖ for the two nominal illumination vectors. The dashed line in panel C marks equal distances. The ring 4 images contributed no parameters to this prediction. Nothing in the field survey was applied to the reconstructed object or used to calibrate a gain.

| Ring | Correct crop pairs using ring 2 | Correct across all tiles | Best fixed winner per pair | Correct on high-transmission tiles | Correct for distance differences >6 bins on those tiles |
|---|---:|---:|---:|---:|---:|
| 4 | 11 / 12 | 86.0% | 73.3% | 87.3% | 98.1% |
| 5 | 17 / 18 | 79.8% | 77.9% | 82.1% | 93.2% |
| 6 | 22 / 24 | 79.8% | 70.6% | 83.6% | 93.4% |

The fixed-winner comparator chooses the brighter LED by majority vote after seeing every tile, once per pair. It asks how much a fixed brightness ranking can explain. It does not simulate angular scattering. When the two distances differ by more than six bins, every ring 4 pair reverses its median brightness ranking between the two predicted sides. This separation threshold is exploratory. The [sensitivity table](tables/direction.csv) includes other separations and tile selections. The 1,936 tiles include 1,420 above the brightness threshold. They are spatially dependent observations of one chart. For ring 1, deep inside the pupil, the same rule is correct on just 46.7% of all tiles. The direction rule works best near the aperture boundary.

![All 24 ring 4 source frames](ring4.png)

The peripheral bright areas track where the direct beam approaches or crosses the pupil edge. At the crop the closest predicted corner for LED 15 lies about 26.9 bins from center. Finite angular source width, pupil roll-off and aberrations make the exact transition uncertain. The raw evidence cannot establish that the unscattered beam enters this crop. A field-dependent background or scattering asymmetry may also contribute.

[Bright-field arc survey](tables/bf_survey.csv) · [Local image brightness by distance](tables/distance.csv) · [Predicted and observed crop arcs](tables/crop_arcs.csv)

## Why the gain ratio is so large

I reprojected the two 1,000-update split 0 solutions. In the real crop the arc shifts were (−5, −5) on ring 1 and (−5, −4) on ring 2. Both the free-gain and geometry-only solutions produced (0, 0) on both rings. The estimator compares the log Fourier magnitude just inside and outside a shifted 25.5-bin semicircle, after subtracting the angular mean, using the earlier study's integer search. The earlier phase-initialized fit produced (−5, −5) and (−6, −5) at 200 updates. The model can represent a tilt through object phase, and the fitted state matters.

On the demosaiced crop input the observed standard deviations are 3.60 and 13.38 counts. The geometry-only model predicts 6.10 and 1.59 counts at equal gain before any background. It has the ordering backwards. In addition, the image under 03 correlates more weakly with its prediction. The saved gains were 0.157 and 5.541 relative to the bright-field geometric mean. Their ratio is 35.21. Estimated constant backgrounds are 3.43 and 14.40 counts.

For an exact diagnostic I refit the two scalars per frame with the object and pupil held fixed, dropping all ring constraints. Let u be the unit-gain intensity, p = gu + b and y the measured intensity clipped below at −0.01 in the normalized units of training. Minimizing the squared differences of square roots with the original stabilizer yields the interior stationarity condition

$$
g = \mathrm{corr}_w(u,y)\frac{\mathrm{sd}_w(y)}{\mathrm{sd}_w(u)},\qquad
w = \frac{1}{\sqrt{p+0.01}\,[\sqrt{p+0.01}+\sqrt{y+0.01}]}.
$$

All four fitted scalars are positive. The ratio 15/03 is 2.58 from the weighted correlation ratio, multiplied by 3.28 from the measured spatial spread and by 4.54 from the inverse model spread, giving 38.48. These factors are an algebraic decomposition at the optimum. They are not independent causes.

![Effect of the two in-crop arc shifts](shift.png)

## A controlled change to the forward prediction

I applied a linear phase ramp to the saved object at prediction time. Its slope came from the in-crop bright-field measurements alone. Amplitude, the existing phase structure and pupil were held fixed apart from that ramp. In every comparison I reoptimized only nonnegative gains and backgrounds with the same square-root training objective. This is a diagnostic over all 24 ring 4 images, including six images held out during reconstruction. Because the two scalars use all pixels, these are conditional fit errors and do not count as held-out validation.

| Geometry-only field | Equal-gain contrast ratio 15/03 | Independently fitted gain ratio 15/03 | SD of log gains | Mean loss change |
|---|---:|---:|---:|---:|
| Unchanged | 0.261 | 38.48 | 0.947 | Reference |
| Ring 2 shift (−5, −4) | 2.816 | 1.035 | 0.486 | +20.2% |
| Ring 1 shift (−5, −5) | 3.717 | 0.700 | 0.490 | +22.4% |
| Reversed ring 2 shift | 0.026 | 1,394 | 1.631 | +23.1% |

The original free-gain field also shows this pattern. The ring 2 shift reduces its gain ratio from 41.5 to 3.57 and its log-gain spread from 0.925 to 0.577 while increasing pixel loss by 22.1%. The near equality of the gains in one case is sensitive to the exact field and shift. LED 15's spatial correlation in the geometry comparison falls from 0.657 to 0.302 despite better contrast magnitude. The rest of the reconstructed field has already adapted to the previous alignment.

The evidence implicates a mismatch in the angular response of the fitted solution. It leaves open the cause of that mismatch and its contribution to the halo. A common offset and a linear object phase ramp are interchangeable, as are some forms of optical curvature and object phase. A follow-up fit should parameterize the common slope and curvature explicitly, remove the same phase modes from the residual object to avoid duplicating them, and jointly optimize against the original crop. Independent checks would be reproduction of the bright-field arcs, dark-field image structure on withheld measurements, and the recovered edge and bar profiles. No target-specific calibration enters that proposal.

[Gain decomposition](tables/decomposition.csv) · [Per-LED shift results](tables/shift.csv) · [Split 0 summaries](tables/shift_summary.csv)

## Reproduction

The included data tables, binned green measurements, saved pair projections and figures can be inspected directly. Run `python decompose.py`, `python analyze.py` and `python figures.py` with NumPy, SciPy, pandas and Matplotlib to recalculate the gain decomposition, pair checks and shift plot. To regenerate the full-frame views and verify the survey, supply the [source directory](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9) containing info.json and captures.

```bash
scratch=$(mktemp -d)
python extract.py "$SRC" "$scratch"
python survey.py "$SRC"
python analyze.py
python figures.py "$scratch"
```

For a fresh model replay, place the two folders in the [full July radiometry archive](../imaged-july-radiometry-full.zip) beside this folder. The optional earlier phase200 comparison is read only if imaged-reference-test/states/plus/0200.npz is present. Use the ImAGeD PyTorch environment for replay.py and shift.py. These commands regenerate the supplied outputs.

```bash
scratch=$(mktemp -d)
"$IMAGED_PYTHON" replay.py "$scratch"
python arcs.py "$scratch"
python decompose.py
"$IMAGED_PYTHON" shift.py "$scratch"
python score_shift.py "$scratch"
python analyze.py
python figures.py
```
