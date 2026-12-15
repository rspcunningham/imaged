# What makes the white rim grow in the July FPM reconstruction?

**The excess rim is sensitive to the strength of frequencies just beyond the bright-field limit.** Replacing the 44–48 cycles per field band in the 1,000-update complex field with its 200-update values removed 22.0 percentage points of overshoot. Replacing 40–60 removed 40.7 points. A single positive multiplier on 40–60, preserving all Fourier phases, removed 33.9 points. The comparison localizes most of the *growth* after 200 updates. The original rim has other possible contributors, including ordinary ringing from truncation.

![July spectral response and band swap](transfer.png)

## What happens near 42.4 cycles?

A registered binary chart lets us distinguish total Fourier magnitude from the part that follows the chart. In each annulus, fit one complex scalar H multiplying the ideal chart coefficients. Compute correlation before averaging the four angular splits. An ideal matched reconstruction inside the passband has unit magnitude ratio, unit response, unit correlation and zero phase difference.

| Cycles per field | Total magnitude ratio | Magnitude of H | Complex correlation | Mean absolute phase difference |
|---|---:|---:|---:|---:|
| 32–36 | 0.77 → 0.83 | 0.51 → 0.54 | 0.67 → 0.64 | 35° → 38° |
| 36–40 | 0.95 → 1.10 | 0.43 → 0.57 | 0.45 → 0.52 | 53° → 49° |
| 40–44 | 1.07 → 1.71 | 0.27 → 0.51 | 0.25 → 0.30 | 69° → 67° |
| 44–48 | 1.14 → 2.05 | 0.21 → 0.49 | 0.19 → 0.25 | 74° → 71° |
| 48–52 | 1.31 → 2.73 | 0.16 → 0.31 | 0.12 → 0.11 | 84° → 85° |

Arrows go from 200 to 1,000 updates. The [table with 500 updates](tables/field_summary.csv) gives the lower edge of each four-cycle interval. The RMS magnitude ratio can exceed one even as the chart response remains below one. A substantial part of the reconstructed field is poorly described by a common complex multiplier on the chart. That remainder may contain real spatially varying phase, geometry errors, anisotropic response, and artifacts. It is unsafe to call all of it hallucinated.

**There is no convincing sharp step pinned to 42.4.** At 1,000 updates, in the four cycles immediately below and above the mean bright-field limit, the chart response magnitude changes from 0.55 to 0.50. With alternate registration it goes from 0.55 to 0.59. Excluding group 8 element 6 and group 9 gives 0.60 to 0.68. The sign changes. Complex correlation, by contrast, falls in all three cases, from 0.38 to 0.25, 0.39 to 0.29 and 0.39 to 0.26. A scan of neighboring boundaries finds similar or larger declines elsewhere. The high-frequency transition is broad at this resolution.

![Registration and robustness](registration.png)

Group 8 element 6 has a nominal fundamental near 42.4. The result survives masking it out. A simulated ideal chart projected through each fitted union of pupils recovers a response of 1.00 on both sides. Deliberately halving the coefficients above 42.4 gives 0.94 and 0.56 after windowing. Inserting a 45° phase jump produces fitted offsets of about 5° and 40°. These controls demonstrate sensitivity to large steps under perfect chart assumptions. They do not exclude smaller steps in the real object.

## Which change actually brightens the rim?

The interventions operate on the **unmasked Fourier transform of the recovered complex field**. They need no registration to the ideal bars. Each condition starts with the late field, changes only the indicated coefficients, transforms back, squares the magnitude, and remeasures both the white reference and the peak location. A smaller percentage means a dimmer rim.

| Change to the late field | Peak above white |
|---|---:|
| Original 200-update field for reference | 28.4% |
| Original 1,000-update field | 71.7% |
| Return 40–44 to 200-update values | 74.0% |
| Return 44–48 to 200-update values | **49.7%** |
| Return 48–52 to 200-update values | 60.4% |
| Return 40–60 to 200-update values | **31.1%** |
| Return only magnitudes in 40–60 | 34.2% |
| Return only phases in 40–60 | 60.5% |
| Scale 40–60 to match its earlier RMS magnitude | 37.8% |
| Return the nominal bright-field union only | 69.9% |
| Return only the dark-field support outside the bright-field union | 28.7% |

The 44–48 band was selected after examining all four-cycle bands. Its replacement cut overshoot in all 12 feature-by-split comparisons, averaging 11.1 points on the square, 20.1 on the largest bars, and 34.9 on the smallest group 8 bars. A raised cosine centered at 46, falling to zero at 42 and 50, gave 52.2%. Aligning the early field to the late field using the whole image instead of the blank patch gave 48.8% for the hard 44–48 swap. Matching 40–60 RMS used one scalar per split, averaging 0.523. The effects of separate interventions do not add because intensity and peak selection are nonlinear.

A frequency of 46 cycles across 896 object pixels has a half-period of 9.74 pixels. This is close to July's 10.08-pixel peak-to-trough distance. The synthetic outer radius near 81.4 would suggest 5.50 pixels for an ideal step. The spacing is a consistency check. The spectrum contains more than one sinusoid.

![Image, rim and held-out comparison](interventions.png)

## Do other measurements favor those coefficients?

I reprojected the modified fields through the original 1,000-update pupil and evaluated the 128 held-out off-axis images, 32 per split. For each LED and condition I recalibrated a nonnegative gain and a constant background on one subset of pixels and scored the remaining pixels, rotating through four guarded masks as in the July comparison. The loss is mean squared error in square-root intensity with the original 0.01 offset. The baseline agrees with the archived per-LED scores to within 7 × 10⁻¹² in absolute loss.

| Change in mean held-out loss | Ring 1 | Ring 2 | Ring 4 | Ring 5 | Ring 6 |
|---|---:|---:|---:|---:|---:|
| Return 44–48 to 200-update values | +0.004% | +0.03% | +2.93% | +3.07% | +1.80% |
| Return 40–60 to 200-update values | +0.12% | −0.33% | +6.20% | +11.37% | +7.10% |
| Scale 40–60 by about 0.52 | −0.16% | −0.75% | +3.03% | +9.45% | +8.92% |

Positive entries mean worse predictions. Each percentage compares two ring means. With the 44–48 swap, dark-field loss rose for 74 of 108 LEDs and every dark-field ring mean rose in all four splits. With the wider scaling intervention, 76 of 108 dark-field losses rose, including 29 of 36 on ring 5. All 12 ring 2 losses fell. Several ring 1 changes are effectively zero. The [per-LED table](tables/led_scores.csv) and [summary with medians](tables/led_summary.csv) show the variation.

**The model uses this band for more than the rim.** Scaling 40–60 lowers the mean fitted intensity modulation across the six group 9 patterns from 0.551 to 0.351, a 36% drop. The narrow swap takes it to 0.472. These are sinusoid amplitudes at the nominal bar frequency, measured over two periods around the middle stripe. They measure contrast, and do not establish correct geometry. The edits change the whole image. The held-out result supports useful signal in the band and leaves open how much the halo itself helps prediction.

A further check fitted the change in a radial chart response outside all three test regions and applied it to the ideal chart. At fixed pixels 4–6 beyond the three edge markers, the measured mean intensity rise was 0.419. Transferring the fitted complex change onto the 200-update field predicted 0.016. Directly fitting the displayed intensity change predicted 0.134. This particular shared radial model misses most of the local effect. Registration, field phase, direction and spatial variation can all matter.

## Method and limits

- The data are the [July 28 USAF target](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9) and the archived SN fits from the [July comparison](../imaged-july-comparison/README.md). All use a learned pupil, separate LED gain and constant offset, and 97 training images. Ring 3 and its dark frame were excluded before fitting. These are four overlapping splits of one capture set. Band selection and the follow-up interventions are exploratory.
- Each complex field is divided by its RMS magnitude on the original white patch and rotated so the mean there is real and positive. The chart contains an 88-pixel square and 18 vertical or horizontal triplets. Each triplet spans 2.5 periods at nominal magnification 2.7×, with 50% duty. The field is 896 pixels across, about 92.9 µm. One cycle per field is about 10.76 line pairs/mm.
- I estimated centers from the average of 21 unique white-normalized bright-field images. The fit allows translation per feature, a common Gaussian blur, feature contrast and a common background. This uses the whole set for chart localization only. The field swaps and held-out reprojection do not use those coordinates. An alternate alignment uses the 500-update mean intensity. The finest features are least certain, with up to 5.5 pixels between center estimates. Other checks vary pitch by ±3%, duty from 45% to 55%, translation by two pixels, and orientation by ±0.02 radians.
- For the spectral estimates, apply the same tapered spatial window to the registered ideal field minus one and to the normalized reconstruction minus one. Call their Fourier transforms X and Y. The fitted coefficient is H = Σ conj(X)Y / Σ|X|². The total magnitude ratio is ‖Y‖/‖X‖. Complex correlation is |Σ conj(X)Y|/(‖X‖‖Y‖). Phase difference is the average absolute wrapped angle of conj(X)Y weighted by |X||Y|, with 90° expected for independent uniform phases. This describes phase of the Fourier coefficients, distinct from phase at an object pixel. It is an empirical chart comparison, not an independently calibrated optical transfer function.
- The three exterior edge strips use x ranges [484,544), [605,669), [243,290) starting at y = 225, 593, 588. I take the maximum of each strip-averaged intensity over the first 14 rows before averaging results. Frequency intervals include the lower endpoint and exclude the upper endpoint. The band swap uses the full field. The separate [additive analysis](tables/edge_bands.csv) decomposes the change at fixed positions using ΔI = Re[(z₁ − z₀) conj(z₁ + z₀)]. Its field contributions sum to the observed change to numerical precision.
- The bright-field envelope is the maximum reach of the center and rings 1–2. The support tests use hard disks at the fitted radii. The actual model has a soft pupil and fractional LED positions, so it can retain weak sensitivity outside a nominal boundary. The exact physical chart transmission and phase are unknown. Neither the correlation decline nor the band intervention identifies a unique forward-model error.

## Reproduction

Run `bash run.sh` here with NumPy, SciPy, pandas and Matplotlib. This uses the bundled complex fields, bright-field average, LED positions, optical parameters and saved LED scores. To also recompute held-out predictions, run `IMAGED_PYTHON=/path/to/python bash run.sh --reproject` with a Python environment containing NumPy, PyTorch and jaxtyping. The ZIP contains the required subset of the sibling July study, including [ImAGeD](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd) source and license. Extract the ZIP into a fresh folder to keep the sibling paths intact.

[Band estimates](tables/bands.csv) · [One-cycle estimates](tables/fine.csv) · [Step controls](tables/boundary.csv) · [Geometry checks](tables/sensitivity.csv) · [Individual swaps](tables/swaps.csv) · [Scale controls](tables/scaled.csv) · [Bar modulation](tables/bars.csv) · [Transfer across regions](tables/prediction.csv)
