# What was constrained, and what was measured?

## Source of the scale estimates

July has no independent photodiode, radiometer or flat-field measurement of how much light each LED delivered to the sample. It has raw sensor frames, dark references, known exposure times, LED coordinates and a large USAF chart. The exposure times are 12 ms for the center and rings 1–2, then 24, 30 and 60 ms for rings 4–6. These times are already divided out in the original preprocessing. They do not measure illuminator power.

The 224-pixel reconstruction crop lies within the 1,232-pixel raw frame. Seven pairs of much coarser triplets lie fully outside it. I used groups 5.3–5.5 and 6.2, 6.4–6.6, with horizontal and vertical versions of each element. Each pair has nominally the same opaque area. There is no overlap with the scored reconstruction patch or bar profiles. The exposures, hardware and physical specimen are shared. An error in the scattering model can bias this target-based calibration.

![Where the scale came from](calibration.png)

I averaged the two green samples in each 2×2 Bayer tile after subtraction of the matching dark references and divided by exposure. I left out ring 3 and its dark frame. For bright-field I used the mean of three clear-area readings minus the interior of broad opaque bars. For dark-field the first subtraction against a distant blank gave unphysical negative powers for some views. The [rejected estimator](tables/led_calibration.csv) and its [sensitivity](tables/sensitivity.csv) remain available for audit. It was never used for the refits.

For each coarse pair, I instead subtracted the mean signal over the horizontal triplet from the mean over the vertical one, within one illumination. This removes an additive term common to the two regions. I assumed a zero-phase, opaque-on-clear pattern. For period p in camera pixels and frequencies u across the bars and v along them, the Fourier transform of the occluding part up to translation is

$$
B(u,v)=\tfrac{p}{2}\,\mathrm{sinc}(pu/2)\,[1+2\cos(2\pi pu)]\, 2.5p\,\mathrm{sinc}(2.5pv).
$$

Here sinc uses π in the argument. For each LED I integrated |B|² over the shifted nominal pupil for each orientation and divided by the area of the matched measurement box. I used a 192×192 midpoint rule on the bounding square. This uses the total power of an isolated ideal pattern to approximate the signal in a finite box. It assumes little spill across the boundary and no unscattered beam. The nominal calculation uses NA 0.15, magnification 2.7, wavelength 525 nm and pitch 1.12 µm. The signal difference depends on the illumination angle because differently oriented bars scatter different amounts into the objective.

For LED i let x be the vector of predicted vertical-minus-horizontal differences and y the measured ones. The through-origin slope xᵀy / xᵀx estimates an effective intensity gain. Directions with almost equal predictions are uninformative. I kept LEDs with xᵀx at least 20% of the maximum for that ring. Those admission decisions use geometry only. Each split uses only its own training images for the medians. The anchor is the median retained slope in each dark ring divided by the median bright-field reading. The centers, boxes and sensitivity checks are exploratory.

## Accuracy and controls

- The four-split mean target ratios were 0.437, 0.651 and 0.565 for rings 4–6. These are **effective scales** conditional on the assumed optics. They carry no absolute physical units.
- [Varying the nominal NA](tables/paired_sensitivity.csv) from 0.145 to 0.155 moved the ring 4 estimate from 0.654 to 0.299. Rings 5 and 6 moved from 0.686 to 0.614 and 0.634 to 0.536. Omitting one coarse pair at a time gave [ranges](tables/leave_one_pair.csv) of 0.407–0.568, 0.603–0.669 and 0.522–0.686. Individual LED estimates from groups 5 and 6 had poor agreement. The main restrictions apply to ring scales only.
- For a check on that disagreement I used the position-dependent illumination tilt previously estimated from raw bright-field spectra outside the reconstruction region. I computed local illumination shifts at each coarse triplet and omitted pairs for which the corrected direct beam fell within two cycles of the pupil edge or inside the pupil. The same subset was used across the three angle assumptions. Across the original splits, the predicted vs measured orientation differences had mean Pearson correlations 0.58, 0.84 and 0.83 at nominal angles. Applying the measured tilt gave 0.88, 0.89 and 0.94. Reversing the sign gave 0.04, 0.62 and 0.61. These [correlations](tables/angle_check.csv) concern pooled scattering contrasts. They do not validate each LED power or establish the origin of the tilt.
- One **geometry-only** control uses a Lambertian emitter in a constant-height plane. Inverse square distance, projected area and emission angle give a relative cos⁴ factor. The dark-to-bright targets are 0.930, 0.885 and 0.820. No measured scattering enters this control.
- One **fixed LED** control uses the tilt-corrected slopes. It fixes relative individual LED brightnesses, including measured bright-field contrast. Dark-field slopes are shrunk toward the pooled slope in proportion to the reliability of each orientation difference. The weight on each individual estimate is xᵀx divided by xᵀx plus 20% of the ring maximum. The remaining weight goes to the pooled slope. Its group ratios are 0.656, 0.660 and 0.647 on split 0. This test changes the calibration and the degree of constraint together. The illumination correction enters only in estimating the gains. The reconstruction forward model stays unchanged.

## Training

The primary comparison pairs four new fits with the four archived free-gain fits of the same data, same crop and same 97 training LEDs per split. The controls above are each a separate fit using split 0. The common solver uses a sigmoid amplitude, unconstrained phase, learnable complex pupil and radius, nonnegative constant background for every LED, full-batch AdamW without weight decay, and the original initial object. No prior on the chart, edge shape or fine bars enters reconstruction.

Let gᵢ be an intensity gain. In log gains, before the first gradient and after each Adam step, impose

$$
\operatorname{mean}_{i\in r}\log g_i - \operatorname{mean}_{i\in\mathrm{BF}}\log g_i=\log a_r
$$

for r = 4, 5, 6 with the corresponding anchor aᵣ. The update preserves the common mean log gain and the individual log-gain deviations within each set. The common scale, intra-ring gains, object, pupil and all backgrounds can continue moving. Arithmetic gain averages need not satisfy the same ratios. The fixed LED control projects onto the measured log-gain vector plus one common scalar. Projecting parameters after Adam updates does not guarantee a monotonic loss. The training traces and stored fields make this visible.

## Outcome measures

- The three edge strips use the previous July coordinates. Compute their mean intensity profiles in the reconstruction, divide by the white reference patch and take the maximum from pixel 0 to 13 of each profile. Average the peaks after subtracting one. The next minimum is searched through pixel 24. The local-white variant uses the last ten pixels of each strip. The 40–60 cycle band metric is RMS complex-field magnitude after normalizing the white patch. The amplitude ceiling check uses the original unnormalized object.
- For group 9, use the six fixed triplets registered to pooled bright-field frames in the earlier study. Recheck with the alternate registration, ±2-pixel displacements and ±3% pitch. These coordinates were not used by the solver. At each location, average intensity over the central 1.2 periods along the stripes. Profile correlation is Pearson correlation with a negative cosine at the known pitch over 2.5 periods, centered on the expected middle stripe. Modulation is the sinusoidal amplitude over the central two periods and can be high even when bars are misplaced. A correctly ordered gap must be brighter than both adjacent bars using the central half-width of each stripe. No phase search is allowed in this score. The chart model lacks independent metrology on the exact positions of the finest bars.
- For unseen images, reproject with the fitted pupil using the original PyTorch forward code. The global score recalibrates a nonnegative gain and offset per withheld LED using separate support pixels, rotated over four guarded masks. The local scores use the [earlier July masks](../imaged-july-comparison/assess.py), fitting that LED's gain and offset away from the evaluated regions. This assesses predictive structure once two per-image nuisance parameters are allowed. The held-out data cannot establish absolute LED power. Errors are squared differences in square-root intensity with the original 0.01 stabilizer. The dark-field fine-bar measure averages six region scores over 108 unseen views. All quoted percentage changes compare equal-weight means, except explicitly reported medians.
- A follow-up check separates mean brightness from within-region prediction. Within each region let e be the square-root intensity residual. Exactly, mean(e²) = mean(e)² + variance(e). I report both the original score and the variance term. Subtracting a local mean uses the query pixels for a diagnostic only. It does not change the fitted field. I also repeated this with bar boxes centered on the prior chart registration. Sensor intensity structure has a different frequency interpretation from reconstructed complex field structure.
