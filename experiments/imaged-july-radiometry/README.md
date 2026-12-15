# July gain calibration and the white halo

**Constraining relative ring brightness reduced peak overshoot from 71.7% to 17.7%.** The same number of fine-bar gaps passed the fixed-position check. Both fits passed 32 of the same checks. Each passed one additional check that the other missed. The evidence favors a strong role for the learned brightness scale in the excess rim. Evidence for higher spatial resolution is mixed.

![July reconstruction and fixed-position profile checks](comparison.png)

## Intervention

I used the raw July 28 captures, excluded ring 3 and its dark reference, and ran four new 1,000-update fits. Each fit used the same 97 training LEDs, starting object, optimizer and learned pupil as its archived control. The gain targets come from **seven coarse bar pairs outside the reconstruction crop**. The target regions are disjoint from the reconstructed image. They are on the same specimen and in the same exposures.

The main intervention fixed the ratio between each dark ring's geometric mean LED gain and the bright-field geometric mean. Individual LEDs within each ring, a common brightness factor, each LED's background, and the complex object and pupil could still adapt. There was no postprocessing of the fitted object. July has no measured per-LED irradiance standard. These estimates depend on assumptions about diffraction and pupil acceptance. Two additional fits on split 0 check alternatives.

| Updates | Free-gain rim | Constrained rim | Free-gain group 9 correlation | Constrained correlation | Change in held-out dark-field loss on group 9 |
|---:|---:|---:|---:|---:|---:|
| 200 | 28.4% | 26.5% | 0.210 | 0.226 | +3.63% |
| 500 | 48.9% | 28.3% | 0.286 | 0.286 | −7.10% |
| 1,000 | 71.7% | 17.7% | 0.311 | 0.305 | −12.26% |

The primary comparison is 1,000 vs 1,000 updates. In the four individual splits the rim fell from 67.7% to 25.7%, 73.2% to 8.1%, 83.1% to 15.0%, and 63.1% to 22.0%. It fell in each of the twelve individual strip comparisons. Local white normalization gave 82.7% versus 23.7%. The strongest pixel in a constrained rim strip reached 0.926 of the unit amplitude ceiling. A hard amplitude clip cannot explain the result, though the nonlinear parameterization still changes its sensitivity as the white level increases.

## Why the frequency result matters

At 1,000 updates, the fitted dark-to-bright gain ratios for rings 4, 5 and 6 averaged 0.545, 0.377 and 0.215 in the original runs. The external targets averaged 0.437, 0.651 and 0.565. The RMS field strength in the 40–60 cycle band fell by 37.8% when these ratios were constrained. That is the same band implicated by the [earlier coefficient swaps](../imaged-july-transfer/README.md). An increase in object Fourier amplitude can be partially offset by a decrease in fitted illumination intensity. The new result tests this mechanism during optimization and shows why the calibration freedom matters.

The residual rim has a mean height close to the previous ideal hard-aperture estimate of 16.3%. **The profile still disagrees with the ideal aperture.** The following minimum remains 23.5% below white and 10.6 pixels from the peak, compared with about 8.0% and 5.7 pixels in the ideal simulation. Matching just the peak height would be misleading.

![Training trajectory and prediction](diagnostics.png)

## What happened to the smallest bars?

The primary measurement compares the six group 9 profiles to the known pitch and expected position, with registration held fixed between the two arms. A correct gap must be brighter than both neighboring bars. Each of two gaps in six patterns is evaluated across four overlapping splits. These are repeated observations of the same chart.

| Group 9 measure at 1,000 updates | Free | Ring constraint |
|---|---:|---:|
| Correctly ordered gaps | 33 / 48 | 33 / 48 |
| Triplets with both gaps correct | 16 / 24 | 15 / 24 |
| Correlation of profile with expected sinusoid | 0.311 | 0.305 |
| Correlation of 2D strip with expected pattern | 0.232 | 0.260 |
| Mean intensity modulation at the bar frequency | 0.544 | 0.362 |

The horizontal bars of 9.1 and 9.2 have better profile correlation, while 9.1 vertical and 9.3 horizontal have lower correlation. Both fits reverse much of the nominal 9.2 vertical pattern relative to the primary registration. These results depend on where the physical bars sit. With the earlier alternative registration based on a 500-update image, the gap count goes from 39 to 44 out of 48 while profile correlation goes from 0.640 to 0.633. This dependence limits a claim about resolution. We lack independently measured bar positions and the true complex transmission of this individual target.

![Profiles of the six group 9 triplets](profiles.png)

## Held-out measurements

I reprojected all new fits using the original PyTorch forward model. Each off-axis illumination was withheld once. Gain and background for that frame were fitted on spatially separate support pixels exactly as in the previous study. A positive change in the table means higher error. Percentages in the first column use ratios of pooled losses. The median is computed across individual paired LED changes.

| Region at 1,000 updates | Change in mean loss | Median LED change | LEDs improved |
|---|---:|---:|---:|
| Entire frame, all LEDs | +2.14% | −1.26% | 76 / 128 |
| Three rim neighborhoods, all LEDs | +3.23% | −0.30% | 69 / 128 |
| Entire frame, bright-field | +3.09% | +2.84% | 5 / 20 |
| Entire frame, dark-field | −2.14% | −2.19% | 71 / 108 |
| Group 9, dark-field | −12.26% | −3.73% | 68 / 108 |
| Group 9, ring 4 | −10.53% | −4.11% | 16 / 24 |
| Group 9, ring 5 | +2.73% | +0.53% | 17 / 36 |
| Group 9, ring 6 | −23.51% | −13.33% | 35 / 48 |

The dark-field group 9 improvement holds in all four splits. Omitting any one LED leaves an 11.46–12.86% gain. Overall mean training loss rose 6.80%, and held-out bright-field group 9 loss rose 6.52%.

**About 90% of the dark-field group 9 loss reduction came from predicting the average brightness of each region more accurately.** Decomposing square-root intensity residuals into their patch mean and their deviations, the mean component fell 35.0%. Within-patch residual variance fell 1.75%, with improvements on 51 of 108 LEDs. Repeating on recentered regions gave 1.84% lower within-patch error. These small differences are useful checks on generalization. They do not establish additional resolved spatial modes.

## How sensitive is this to the calibration?

These controls compare **split 0 only**, at 1,000 updates. Loss changes are relative to the free fit on this split. The geometry control assumes Lambertian emission. The last row uses tilt-corrected external estimates and fixes all LED ratios, changing both the estimates and the amount of freedom.

| Fit | Overshoot | Correct gaps | Profile correlation | Held-out dark-field group 9 loss change | Overall held-out loss change |
|---|---:|---:|---:|---:|---:|
| Free gains | 67.7% | 8 / 12 | 0.384 | Reference | Reference |
| Constrained ring means | 25.7% | 8 / 12 | 0.346 | −15.08% | −0.21% |
| Geometry only | 6.1% | 8 / 12 | 0.273 | −15.07% | +1.12% |
| Fixed LED ratios | 18.7% | 5 / 12 | 0.161 | +8.99% | +2.51% |

![Split 0 controls](controls.png)

**The ring constraint leaves a loophole.** In every primary fit, one ring 4 exposure ended up with less than 1% of the bright-field geometric mean gain. This was imG-04-03.npy on splits 0–2 and imG-04-05.npy on split 3, where the former was withheld. The most extreme ratio was about 0.00000091. A single tiny value can depress a geometric mean substantially. Ring 4's arithmetic mean relative to the bright-field arithmetic mean actually rose from 0.84 to 1.02 even though its geometric ratio fell from 0.545 to 0.437. See the [gain distributions](tables/gain_distribution.csv) and [individual exposures](tables/gains.csv).

## Interpretation

The large excess halo is avoidable while retaining most of the fine-bar structure observed in this test. The scale assigned to dark-field illumination can strongly affect the object estimate. The data still leave open which part of the optical model lets the unconstrained fit drift. A smaller peak alone is a poor criterion for choosing a calibration, as the geometry and fixed-LED controls illustrate.

The most informative physical check would measure irradiance at the sample for each LED with a calibrated detector, or image a scattering standard of known angular response with matched camera gain and recorded exposures. A clear blank seen through the same objective misses the direct dark-field beam. An independent reference would help distinguish source power errors from pupil, angle or scattering errors that the fitted gains absorb.

## Verification and data

I checked the 18 saved checkpoints of the six new fits against the original PyTorch forward calculation. The largest relative training loss discrepancy was 1.33 × 10⁻⁷. The largest recorded constraint error was 1.04 × 10⁻⁶ across checks every five updates.

- [Experiment plan](design.md), [calibration and scoring methods](method.md), [reproduction instructions](reproduce.md)
- [Object scores](tables/object.csv), [gap checks](tables/gaps.csv), [registration sensitivity](tables/bar_sensitivity.csv), [paired comparisons](tables/paired_results.csv)
- [Held-out scores](tables/led_summary.csv), [within-patch errors](tables/detail_summary.csv), [forward verification](tables/validation.csv)

The sibling reports linked in this document are contextual references to earlier work. Their associated figures and data are in their original workspace folders.
