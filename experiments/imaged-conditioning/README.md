# Which directions are weakly constrained in the July fit?

**Two effects separate.** Bright-field sensitivity collapses around the predicted 42-cycle boundary. The dark-field contribution stays nearly flat there. The gain ambiguity is strongest when existing Fourier coefficients change scale together. An isolated sinusoidal perturbation around 42 has very little overlap with gain or background changes.

![Frequency and calibration tests](conditioning.png)

## A sharp transition in which measurements contribute

These are four original fits on the same July 28 USAF chart at 1,000 updates. Each fit used 97 training illuminations, one shared pupil and a separate gain and nonnegative offset per LED. We hold the learned pupil fixed here. The center and rings 1–2 give 16 bright-field views. Rings 4–6 give 81 dark-field views. Ring 3 and its dark reference are excluded. We probe only training measurements. These are overlapping angular splits on one chart.

| Nominal cycles per 896-pixel field | Bright-field | Dark-field | All | Removed by calibration |
|---:|---:|---:|---:|---:|
| 32 | 2.861 | 0.614 | 3.475 | 0.06% |
| 38 | 1.382 | 0.629 | 2.011 | 0.13% |
| 40 | 0.983 | 0.633 | 1.616 | 0.12% |
| 42 | 0.405 | 0.631 | 1.035 | 0.32% |
| 44 | 0.202 | 0.627 | 0.829 | 0.71% |
| 46 | 0.167 | 0.616 | 0.783 | 0.59% |
| 56 | 0.113 | 0.465 | 0.579 | 0.47% |
| 80 | 0.047 | 0.056 | 0.104 | 0.80% |

The entries are fixed-calibration squared sensitivities × 1,000 for unit-RMS fractional amplitude modulations. Group contributions use the same denominator of 97 LEDs. From 38 to 44, the bright-field contribution falls 85.4%, dark-field falls 0.26%, and total falls 58.8%. Dark-field contributes 31.3%, 60.9% and 75.7% at 38, 42 and 44. The total continues to fall farther out. There is no isolated minimum at 42. Phase sensitivity falls similarly from 2.029 to 0.862 in these units. Differences between orientations are substantial. At nominal 42 the amplitude values are 1.49, 1.13, 0.87 and 0.65 along 0°, 45°, 90° and 135° respectively.

The support threshold refers to a complex field under an approximate circular pupil. Our multiplicative gratings shift a copy of the whole reconstructed object spectrum, so they remain visible in some bright-field views past 42. The actual operator includes fractional tilts on a finite crop, a smooth pupil edge and pixel integration. Intensity frequencies need not coincide with field frequencies.

## Gain confounding is collective

Rescale the existing complex object Fourier coefficients over each indicated radial band, preserving their relative phases. The entries below are the percentage reduction in local squared sensitivity after projecting out per-LED gains and/or offsets. Pooling sums the squared responses and then takes the ratio. Effects of separate nuisance parameters overlap.

| Band or direction | Both at 200 | Gain at 1,000 | Offset at 1,000 | Both at 1,000 |
|:---|---:|---:|---:|---:|
| 26–36 | 23.9% | 18.7% | 3.1% | 19.1% |
| 37–46 | 43.3% | 42.9% | 7.4% | 43.1% |
| 47–60 | 48.6% | 58.1% | 10.4% | 58.4% |
| 61–82 | 21.2% | 34.4% | 9.4% | 35.1% |
| 37–60 | 59.9% | 67.1% | 12.2% | **67.3%** |
| 43–82 | 61.1% | 71.5% | 14.1% | **71.7%** |
| Rotate phases together over 37–60 | 0.19% | 0.10% | 0.02% | 0.15% |
| Edit only the three rim strips | 1.17% | 0.86% | 0.53% | 0.96% |

At 1,000 the 37–60 result spans 64.3–69.8% across splits. Dark-field provides 94.4% of the fixed sensitivity for this coordinated direction. Calibration absorbs 71.2% of the dark-field contribution versus 1.0% of bright-field. Within the outer rings the respective absorbed shares are 59.5%, 76.5% and 83.3% for rings 4, 5 and 6. In the measured 200-to-1,000 change in the aligned complex field, restricted to 37–60, the final local Jacobian loses 57.4% to calibration. That diagnostic uses the earlier field multiplied by the single complex scalar minimizing its distance to the later field. The rim control changes only amplitude above the white RMS in rows 0–13 of the three original strips, keeping phase fixed.

For a whole-field scale change, inverse-square changes of every gain cancel it exactly. This global ambiguity also explains a caveat about fractional reductions. Rescaling 0–42 gives a 99.82% reduction and rescaling its complement above 42 gives 59.85%. Their **absolute** profiled squared responses match because the sum of the two directions is a global scale change. The lower band starts with a much larger direct response. The 37–60 interval has no special claim to uniqueness. It was selected from earlier analysis of the intensity images. Here it indexes the complex field.

## What was measured

Let the incident complex field be z, the tilted pupil operator for LED i be Aᵢ, and the pixel averaging operator be B. For predicted pre-calibration intensity sᵢ = B|Aᵢz|² and μᵢ = gᵢsᵢ + bᵢ, the residual in the July objective is √(μᵢ + 0.01) minus the square root of the clipped, offset observation. The linearized prediction in a field direction h is

    dᵢ = gᵢ B[2 Re{conj(Aᵢz) Aᵢh}] / (2√(μᵢ + 0.01)).

The squared sensitivity is the mean of d² over all 97 × 224² fitted samples. Twice this number is the directional Gauss–Newton curvature of the mean squared residual. For unconstrained infinitesimal gain and background compensation, project dᵢ orthogonally off the two columns [gᵢsᵢ, 1] / (2√(μᵢ + 0.01)) independently on each LED. The positive fitted parameters allow these local directions. This omits residual-weighted second derivatives and allows no compensating changes in pupil or other free object directions. A 67% reduction is in squared response to that perturbation. It is neither a loss improvement nor a causal estimate of how much halo is due to gains.

Directions for single gratings are h = z√2 cos or z√2 sin and their phase counterparts ih. Average the two quadratures and four orientations per radius, then all four fits. Frequencies are rounded to the nearest integer vector component. Axial 42 is exactly 42 and diagonal 42 is 42.43. The field spans 92.9 µm, giving about 10.76 line pairs/mm per cycle. The original square-root loss weights intensity derivatives by 1/[4(μ + 0.01)] in squared norm. This is the actual training metric. It does not model physical shot noise, exposure noise or demosaicing covariance. An unweighted intensity-MSE control gives an 84.7% total amplitude drop between 38 and 44, with dark-field contributing 11.4% at 42 instead of 60.9%.

We also diagonalized the Gram matrix of 12 simultaneous real scale and phase directions over six orthogonal bands spanning 26–82, normalized to the same relative field RMS. The average minimum eigenvalue stays near 0.00014 as calibration is freed. The mean largest drops from 0.00563 to 0.00447 and the mean condition number of this restricted Gram matrix drops from 39.0 to 31.1. Calibration can absorb a great deal of a chosen coordinated direction without creating a worse condition number in that restricted basis. These tests do not estimate the full Hessian spectrum, establish optical mismatch or prove the origin of the halo.

## Verification and data

The direct tilted FFT implementation matches the original PyTorch forward model on seven representative LEDs within 5.7 × 10⁻⁷ relative raw prediction error. Central differences on the underlying quadratic intensity at (30, 30) agree within 2.1 × 10⁻⁵ relative derivative error for all four quadratures. The accelerated annular operator matches direct grating tests within 6.4 × 10⁻⁷. All training losses agree within 1.5 × 10⁻⁷ relative. The whole-object scale and phase null checks pass to 6 × 10⁻¹⁴ relative squared response. See [audit](tables/audit.json) and [vendor check](tables/validation.json).

[Grating curves](tables/radial.csv) · [By angle and fit](tables/gratings.csv) · [Pooled annuli](tables/annular_pooled.csv) · [Annuli by fit](tables/annular.csv) · [Restricted spectrum](tables/restricted.csv)

The archive includes the small Gram matrices. Run the commands below in this folder. The optional fresh rerun requires the earlier imaged-july-comparison directory beside this one with inputs, results and vendor/src. Linux with g++, libfftw3f.so.3, NumPy, SciPy, Matplotlib and pandas was used. The optional vendor check additionally uses PyTorch and jaxtyping.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sh build.sh
sh build_stack.sh
# Optional fresh measurements
for k in 0 1 2 3; do
    python probe.py "$k" 1000 --mode lite
    python coupled.py "${k}200" "${k}1000"
done
python validate.py
# Summaries and figure from cached measurements
python summarize.py
python bands_report.py
python check.py
python plot.py
```
