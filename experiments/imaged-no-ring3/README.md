# Held-out measurements with ring 3 removed

**Excluding ring 3 reverses the average ranking.** Per-LED offsets reduced calibrated held-out error by 2.17% versus one offset per radius and 6.24% versus no offset. They beat shared offsets on 103 of 128 views, in all four folds and on every retained ring when averaged within each ring.

All 12 reconstructions were fit from scratch on the July resolution chart. The 16 illuminated captures labelled `imG-03-*` and the associated dark reference `darkG-03.npy` were excluded before preprocessing. That dark frame was previously averaged into the 12 ms calibration for the inner rings. The remaining LEDs kept their original fold assignments. Each fold has 97 training views and 32 withheld views, covering all 128 retained off-center LEDs once.

![Prediction error by background model, fold and retained ring](prediction.png)

## How the result changed

| Procedure | No offset | Shared offsets | Per LED | Per LED vs shared |
|---|---:|---:|---:|---:|
| Original fits, 144 test LEDs | 0.8695 | 0.8456 | 0.8523 | +0.79% |
| Original fits, 128 retained test LEDs | 0.6235 | 0.5993 | 0.5872 | -2.02% |
| New fits, 128 retained test LEDs | 0.6074 | 0.5821 | 0.5695 | -2.17% |

Entries are calibrated amplitude MSE × 1,000. A negative final column favors per-LED offsets. The first row uses different test views. The second and third rows compare the same 128 held-out LEDs. The old fits still learned from ring 3. The new fits also use a new dark average and training-only normalization. Changes between the last two rows include these effects.

Most of the ranking change already appears when restricting the old evaluation to the retained LEDs. After refitting, the per-LED advantage is 1.24% on rings 1–2 and 6.70% on rings 4–6. The result holds when [any one LED](influence.csv) is omitted from the average, with a 1.94–2.50% advantage. It also holds when omitting [one entire fold or one remaining ring](sensitivity.csv) at a time. These checks change the score only.

## What information is available on a new view?

The main score freezes the object and pupil. Every method fits one gain and one offset on 7,744 calibration pixels of an unseen view, then predicts a separate set of 23,232 pixels. Four rotations of these masks are averaged per LED. The same number of parameters is available to each model at test time.

| Training offsets | Training | Calibrated | Relative to flat | Gain only | Training only |
|---|---:|---:|---:|---:|---:|
| None | 0.6149 | 0.6074 | 0.7006 | 0.6768 | 0.8591 |
| 6, one per radius | 0.5560 | 0.5821 | 0.6704 | 0.7621 | 0.7731 |
| 97, one per LED | 0.5320 | 0.5695 | 0.6351 | 0.7713 | 0.7823 |

Lower is better. Errors are amplitude MSE × 1,000. The relative score is a unitless ratio to a constant predictor calibrated separately for each view. Gain only fixes the held-out offset at zero. Training only uses the median gain and offset of training LEDs on the same ring and sees no pixels from the held-out view.

**Calibration determines the scope of the result.** Per-LED offsets also win the relative-error comparison. If the new image supplies no calibration pixels, the shared model has 1.18% lower error than the per-LED model using the training-ring medians. When the new image supplies a gain alone, the zero-background model wins.

The [fitted pupil](comparison/fit_diagnostics.csv) shifted too. The effective numerical aperture of the per-LED model changed from 0.1516 to 0.1444 on average and the shared model changed from 0.1529 to 0.1443. These are inferred parameters of the forward model. They do not establish a physical change in the instrument.

## Do unseen views still respond to changed details?

We altered each of 18 bar regions in turn and measured percentage changes in local prediction error. Positive values mean the unedited fit predicted the data better. The intervention tests use separate, spatially distant calibration pixels.

| Training offsets | Weaken bars | Perpendicular control | White control | Insert + | Insert − |
|---|---:|---:|---:|---:|---:|
| None | +15.10% | +0.01% | -0.18% | +17.74% | +19.85% |
| 6, one per radius | +18.02% | -0.02% | -0.05% | +24.07% | +25.08% |
| 97, one per LED | +16.81% | -0.03% | -0.02% | +26.46% | +27.48% |

After pooling over views, weakening the fitted bar component worsened prediction in all 18 regions under all three models. Both learned models also preferred the original white region for both signs of all 18 planted patterns. Other parameters stayed fixed. The controls generally altered less energy, and the feature locations were known, so these results alone do not demonstrate detection of spontaneous reconstruction errors.

![Prediction changes after modifying local structure](local/details.png)

We repeated the [acquisition replay](local/replay.csv) with five additional views, one per retained noncentral ring, after 97 training images. In the bar-weakening test, maximizing the predicted change per edit favored the unedited fit 100.0% of the time, versus 92.3% for simple angular alignment and 76.9% for random selection. Choosing on the basis of the other eight regions with the same orientation also reached 100%. The acquisition budget changed when the ring was removed.

## Verification and scope

All four training splits matched the repository preprocessing exactly. The largest relative L2 discrepancy across all 384 predictions against a separate full-grid simulation was 5.3e-07. The query errors were recomputed from the saved predictions and measurements across 3,072 calibrations.

The acquisition owner flagged ring 3 after the original result. Report this as a sensitivity analysis on one chart with overlapping training folds and shared dark references. It measures prediction of new illuminations and cannot establish which reconstructed object is most faithful.

[Protocol and reproduction](METHODS.md) · [Per-view scores](paired_views.csv) · [Per-fold results](by_fold.csv) · [Paired comparisons](pairs.csv) · [Per-ring results](rings.csv) · [Local tests](local/README.md)
