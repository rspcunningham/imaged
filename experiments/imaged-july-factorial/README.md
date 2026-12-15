# July ablations on the USAF chart

**The estimated wavefront straightens the fine bars. The shared gain model does most of the work on the excess halo.** Changing how the model represents the light also changes whether it predicts which of two opposite LEDs gives the brighter image. The three effects are distinguishable on this acquisition.

[All eight fits at 200 updates](early.png) · [At 500](middle.png) · [At 1,000](comparison.png) · [Methods and reproduction](reproduce.md) · [Design](design.md)

## What alignment means

Every LED contributes a sloping phase to the field illuminating the object. That slope is its direction in the Fourier model. The base already learns each ring's radius and a shared rotation. It starts with a flat object phase. The alignment switch starts with a measured slope and curvature and lets the optimizer update their three coefficients directly.

![Two contributions to the local change in direction](alignment_map.png)

The first two numbers tilt the wavefront horizontally and vertically. In Fourier space that translates the entire set of sampled spectrum patches together. The third number gives the wavefront a shallow bowl shape, so the local tilt changes across the crop. Nothing in the camera frames is moved or warped. In the code these terms are part of the object's complex phase. Multiplying by a phase ramp has the same optical effect as adding the corresponding shift to every illumination carrier. That ambiguity prevents us from tracing the shift to incorrect LED coordinates, a specific optical component or the specimen from these fits alone.

I estimated the tilt from bright-field Fourier arcs in rings 1 and 2, and the curvature from how those arcs move between overlapping windows of the same training crop. On split 0 the initial correction at center is approximately (−4.88, −4.45) Fourier bins, where one bin is one cycle across the crop. The correction changes by about four bins across its width. These values come from the measurements. No physical dimensions, wavelength, measured powers, LED coordinates, additional chart areas or target pattern enter the new fits. The solver does know the illumination ordering and ring structure. Its inputs are already exposure-normalized and dark-subtracted.

## What straightens the finest bars?

A wrong direction places the pupil over the wrong part of the object spectrum. The forward model then combines the unscattered beam and diffracted orders with the wrong relative weights and phases. Correcting the direction gives the optimizer a consistent starting point for explaining the same structure across illuminations. A free pixel phase can represent that correction, but finding a ramp spanning several whole cycles while also learning the object, gain, pupil and per-LED background is difficult.

I tested that explanation with 16 additional fits at **200 updates**, the checkpoint in the question. They use the point-source, independent-gain branch. The first and last rows below reuse the main experiment. All scores summarize four splits. The images show the same split as the question.

![Tilt, curvature and starting phase controlled separately](alignment.png)

| Phase treatment | Wander, object px | 9.3 stripe fit | 9.3 gaps | Rim |
|---|---:|---:|---:|---:|
| Ordinary pixel phase, flat start | 0.606 | 7.2% | 3/16 | 31.5% |
| Explicit curvature only | 0.619 | 9.0% | 4/16 | 31.8% |
| Explicit tilt only | 0.268 | 59.5% | 13/16 | 27.9% |
| Ordinary pixel phase, measured start | 0.171 | 65.0% | 16/16 | 30.4% |
| Three explicit coefficients, flat start | 0.609 | 8.0% | 3/16 | 32.7% |
| Three explicit coefficients, measured start | 0.170 | 64.5% | 16/16 | 30.6% |

**At 200 updates the starting phase is sufficient to reproduce the benefit.** Starting the three controls at zero only reaches an average explicit tilt of (−0.13, −0.08) bins. Starting them from the bright-field estimate yields (−4.81, −4.37). Tilt captures most of the stripe improvement. Curvature helps in combination. Only the combined switch, with both the measured start and trainable coefficients, was carried to 1,000 in the main factorial. We do not yet know if the initialization alone would retain that advantage late in training.

To measure wander, I followed the phase of the stripe signal along the bars, removed the best straight-line trend and converted the remaining variation to object pixels. A noisy or weak stripe can also increase this score. Stripe fit measures the fraction of two-dimensional intensity variance explained by parallel stripes at the expected pitch. It accepts shifts and reversals. A gap passes a stricter positional test when the expected bright gap exceeds both neighboring dark bars. With a 5% white-level margin the ordinary flat start passes 2/16 and full alignment 13/16. The actual bar locations are uncertain.

[Individual phase diagnostics](tables/alignment_decomposition.csv) · [Matched straightness comparisons](tables/straight_pairs.csv) · [Definitions](reproduce.md)

## What happens after 1,000 updates?

I ran all eight combinations on each of four angular splits with ring 3 and its dark exposure removed. The geometry in the new base comes from the training images and remains trainable. I used 97 training LEDs and 32 withheld LEDs per split, the same 224 × 224 crop and a separate learned constant background per training LED throughout. Each fit ran the full budget without a chart prior, halo penalty or stopping rule.

- **G** models the log gain as a smooth quadratic function of indexed LED position, with six shared coefficients in place of 97 independent values. The two parameterizations have different Adam step sizes, as detailed in the design.
- **A** uses the estimated wavefront and the three explicit coefficients above.
- **S** averages intensities from four directions per LED at a fitted common radius. This tests a simple finite incoherent source. It cannot represent an arbitrary spatial illumination envelope.

![All eight fitted configurations](comparison.png)

| Fit | Halo | Wander, px | 9.3 stripe fit | 9.3 gaps / 16 | All group 9 gaps / 48 | Held-out MSE | Within 9.3 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier fixed-geometry reference | 71.7% | 0.41 | 58.5% | 9 | 33 | 8.205 | 1.924 |
| Matched base | 64.2% | 0.57 | 46.5% | 6 | 23 | 8.713 | 2.020 |
| Shared gains | 60.4% | 1.08 | 24.0% | 9 | 26 | 8.936 | 2.111 |
| Alignment | 74.7% | 0.35 | 38.0% | 12 | 20 | 6.744 | 1.836 |
| Gains and alignment | 47.5% | 0.19 | 59.7% | 12 | 22 | 6.628 | 1.826 |
| Finite source | 84.3% | 0.53 | 40.8% | 4 | 26 | 7.799 | 1.968 |
| Gains and source | 57.4% | 1.09 | 23.8% | 10 | 24 | 7.722 | 1.938 |
| Alignment and source | 82.7% | 0.49 | 40.7% | 14 | 20 | 5.651 | 1.808 |
| All three | **40.7%** | **0.17** | **64.5%** | 12 | 25 | **5.639** | 1.849 |

Both MSE columns are in units of 10⁻⁴. The first uses all 128 distinct withheld illuminations. The second measures spatial residuals inside the two finest patches on 108 dark-field views after subtracting the mean residual of each patch. Lower is better. Gain and background of each unseen view are estimated from separate pixels. The archived fit is an outside reference because all eight new arms change how geometry is initialized and fitted.

### What each switch contributes

The following comparisons switch one factor at a time, averaging over the other two choices and the four splits. That gives 16 paired comparisons per switch. These describe variation within one field of one chart.

| Switch | Mean change in overshoot | Change in 9.3 gaps per fit, out of 4 | Whole-frame MSE | Within 9.3 MSE |
|---|---:|---:|---:|---:|
| Shared gains | −25.0 points | +0.44 | +0.1% | +1.2% |
| Alignment | −5.2 points | +1.31 | −25.7% | −8.9% |
| Finite source | +4.6 points | +0.06 | −13.6% | −3.0% |

**Alignment helps the bar shape most.** At 200 updates it lowered wander from 1.02 to 0.19 pixels in the paired average, improving all 16 comparisons. At 1,000 it reduced wander from 0.82 to 0.30 in 15 of 16. The exception was adding alignment to the free-gain finite-source fit on split 3. With the alternate bar locations the effect at 1,000 is 0.78 to 0.37 pixels, with 14 of 16 improving. At 1,000 the bright-field arc mismatch falls from 6.43 to 0.70 Fourier bins. Every paired whole-frame prediction improves. With a point source and free gains, alignment alone **increases** overshoot from 64.2% to 74.7%.

**Shared gains limit halo amplification.** They reduce the rim in 15 of 16 comparisons. With alignment and a finite source the reduction is 82.7% to 40.7%, and the gain of ring 6 relative to the inner bright-field geometric mean rises from 0.23 to 0.81. In that particular comparison the finest gaps drop from 14 to 12 and the spatial residual within 9.3 increases by 2.3%, despite visibly straighter bars. The model can exchange some object contrast for illumination power. Tying gains changes this tradeoff, without establishing that the fitted powers are correct.

**The finite source helps whole-frame prediction consistently.** It helps that metric in all 16 pairs. Its effect on the halo depends on the other switches. With independent gains and no alignment, overshoot rises from 64.2% to 84.3%. With both other changes on, it falls from 47.5% to 40.7%, the gap count stays at 12/16 and within-9.3 MSE rises by 1.3%. The four-source radius in the full fit ranges from 0.36 to 0.66 bins. Replaying those fields with eight directions at the same radius barely changes the finest spatial score. This effective spread cannot be taken as an estimate of the true LED diameter.

![Alignment and the halo over training](straightness.png)

The matched base goes from 31.5% to 64.2% overshoot between 200 and 1,000. The full model goes from 31.3% to 40.7%. Its finest-gap score slips from 15/16 to 12/16. Even its late rim remains well above the earlier ideal hard-aperture calculation of roughly 16%, and the next dip lies almost ten object pixels from the peak. The excess amplification has been reduced, and its full cause remains open.

### Does the angular correction predict the real asymmetry?

![Opposite LED check](opposite.png)

Split 3 withheld both ring 4 LEDs 03 and 15. Before any gain or background, **every aligned model gets the brighter member right, and every unaligned model reverses the pair**. The ratio of measured mean intensities is 5.06. The matched base predicts 0.39, gains plus source 0.78, and the full model 6.29. The corresponding measured ratio of pixel standard deviations is 3.72, which is insensitive to constant background. The full model predicts 5.48 before gains and 4.27 using its gain function learned from the other illuminations. Across the four splits, the maximum spread of ring 4 training gains is 63.1× for the matched base and 1.59× for the full model. The gain constraint itself limits that spread. The independent ordering check is stronger evidence for the corrected angular geometry.

### Can we claim better resolution?

**We can claim straighter reconstructed stripes and better prediction of withheld data on this crop.** Compared with the matched base, the full fit lowers whole-frame error by 35.3% across 117 of 128 improved views, with a median per-view reduction of 11.9%. Leaving out any individual LED gives a pooled reduction between 29.1% and 36.9%. Within the 9.3 dark-field patches, spatial error falls by 8.5% with 78 of 108 views improving, and all four split means improve. Against the earlier fixed-geometry reference those two pooled improvements are 31.3% and 3.9%.

There is a meaningful limit on the positional evidence. The primary registration gives 6/16 finest gaps in the matched base and 12/16 with all changes. Switching to the archived reconstruction-based positions gives **10/16 and 8/16**. A single global translation estimated outside group 9 gives either 10/16 and 10/16, or 8/16 and 11/16, depending on the coarse frequency range. The earlier reference also passes more of the broader group 9 gap tests than the full model, 33/48 versus 25/48 under the primary registration. Correct spacing and straightness can coexist with a wrong location or polarity. This evidence does not establish a higher physical resolution limit.

The most useful next comparison for the mechanism is to keep the measured phase initialization, let ordinary pixel phase evolve, and test the late trajectory against the explicit three-parameter fit. The early control already shows why the initial phase matters. The next question is whether the residual drift in bar position follows a change in low-order object phase, pupil phase or their shared translation ambiguity.

## Files and checks

[Per-split scores](tables/scores.csv) · [All switch effects](tables/effects.csv) · [Individual settings](tables/pairs.csv) · [Paired held-out errors](tables/paired_led.csv) · [Opposite pair](tables/opposite.csv) · [Finest patterns](tables/finest.csv) · [Registration checks](tables/position_means.csv)

[Score distributions](scores.png) · [Edge and bar profiles](profiles.png) · [Early profiles](early_profiles.png) · [Trajectories](trajectory.png) · Individual angular splits [0](split0.png), [1](split1.png), [2](split2.png), [3](split3.png)

[Verification](tables/verification.json) covers the 108 main and historical checkpoints, 16 additional fits and 3,456 withheld predictions over all checkpoints. Maximum relative discrepancy on independent PyTorch training loss replay was below 3.4 × 10⁻⁷. The prior halo and gap scores were reproduced exactly.

[Study ZIP](../imaged-july-factorial.zip) · [Full ZIP with inputs and fields](../imaged-july-factorial-full.zip)
