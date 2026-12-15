# July radiometric constraint test

Question. Can a brightness constraint learned away from the reconstruction region remove the late rise in the rim and improve the recovery of the finest USAF bars?

## Comparisons

- Use the original four July angular splits. Each contains 97 training images and 32 withheld views. Exclude ring 3 and its dark frame throughout. Compare to the saved SN full-batch joint AdamW fits with per-LED gain, nonnegative background, and a learned pupil. Repeat the same start and 1,000 updates. Show 200 and 500 as trajectory checks.
- Use an independent region in the same exposure, outside the crop. Infer an effective radiometric scale from paired vertical and horizontal elements of coarse groups 5 and 6. The same number of clear and opaque pixels occur in each pair, so differencing rejects a common background. Use nominal LED positions, nominal NA and ideal binary bars to predict the difference in integrated intensity accepted by the objective. Estimate the bright-field scale from contrast in clear and opaque regions. Use the training LEDs alone to choose ratios in each split.
- Hold the geometric mean gain of each of rings 4, 5 and 6 relative to the geometric mean on the central LED and rings 1–2. Keep a common scale, per-LED differences within each ring, per-LED backgrounds, object and pupil trainable. This isolates the effect of relative ring brightness while retaining LED variability. Compare fold 0 separately with a geometry-only control using inverse square distance, projected area and Lambertian emission, jointly proportional to cos⁴ of illumination angle at fixed LED plane height. It has the same constraints but uses no scatter measurements.
- The first coarse estimate using blank subtraction was rejected before reconstruction because some inferred energies were negative. Save those estimates for audit. The external bars are subject to stray light, positional error, partial coherence, spatial variation, and uncertainties about pixel transmission and pupil acceptance. There is no direct LED power measurement. Neither condition is an absolute calibration.

## Readouts

- Primary at the final update. Mean peak above white on the three registered exterior strips, with the next trough, local white, remote white noise and 40–60 cycle field strength as checks.
- Evaluate G9 recovery at all six fixed patterns. Use the same bright-field registration and nominal pitch as the preceding chart study. Test both gaps against their adjacent bars, the Fourier component in phase with the nominal pattern, shape correlation, and the full modulation magnitude. Repeat with alternate prior registration and small perturbations. Hold coordinates fixed across conditions. A change in contrast or peak count on its own does not establish better fidelity.
- Test prediction of unseen captures in all pixels, the G9 regions under rings 4–6, and edge neighborhoods. Use the previous calibration and query masks. Compare paired changes by split and illumination. Use both pooled means and per-view medians.
- These are overlapping folds on one chart. This is an exploratory intervention. The primary estimate must cover all four splits. The geometry arm is a sensitivity control on fold 0. The chart serves as a geometry reference only. No edge or bar score enters the fit or gain estimation for the fine crop.

## Added sensitivity check

After estimating the ratios, the paired slopes for individual lights disagreed between coarse target regions. As a diagnostic I applied the earlier bright-field tilt map to the off-crop calibration targets. It improved predicted versus measured orientation differences on all three rings. I added a strict fold 0 comparison before any of the constrained 1,000-update results were available. It locks every relative LED intensity from external measurements, shrinking weak individual estimates to the ring fit. It allows the common scale and all backgrounds to vary. This changes the source of the calibration and its rigidity together. The nominal ring-only comparison remains primary.
