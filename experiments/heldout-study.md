# Which details survive a new measurement?

*ImAGeD • July 2026 resolution target • four-fold prediction study*

**I'd pursue feature verification.** The per-LED background model fits the training images best, but its predictive advantage depends on how we score the views. A more promising finding is that new measurements distinguish both weakened real detail and added false detail in controlled tests. The next step is to test rival explanations on equal terms.

## Predicting unseen measurements

We trained the same solver with three background models, holding out 36 of the 145 illuminations each time. All 144 off-center views were withheld exactly once. The central view always remained in training. Each of the 12 fits ran for 200 steps on the same 224 × 224 sensor crop.

For the primary score we froze the reconstructed object and pupil. Every method could use 7,744 pixels of a new view to estimate its gain and offset. We scored 23,232 other pixels, left a six-pixel guard between calibration and scoring, rotated the masks four times, then averaged over views. The final model therefore receives some brightness information for the new LED. The training-only column instead substitutes the training ring's median gain and background, without using any pixels of the unseen image.

| Training background | Training | Held-out, calibrated | Relative to flat | Gain only | Training-only calibration | White patch CV |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.8968 | 0.8695 | 0.724 | 0.986 | 3.960 | 10.98% |
| Shared by ring | 0.8090 | 0.8456 | 0.695 | 1.122 | 3.873 | 8.36% |
| Per LED | 0.7653 | 0.8523 | 0.674 | 1.210 | 3.880 | 8.30% |

All errors are squared amplitude errors multiplied by 1,000, except the dimensionless ratio to a flat prediction, computed per view before averaging. White patch CV is the standard deviation divided by the mean of reconstructed intensity. Smaller is better for all columns. Training intensities use the maximum of each training split. The gain-only score fixes the held-out offset at zero. The training column records the loss just before the last update.

**The average ranking is fragile.** Relative to seven ring offsets, fitting 109 separate offsets cuts training loss by 5.40% but increases mean calibrated held-out loss by 0.79%. The per-LED fit wins on 93 of 144 individual views. It improves the mean on rings 1–2 and 4–6, while losing 5.57% on ring 3. The comparison also changes with normalization. The per-LED model wins on the ratio to a flat predictor in every fold. The zero-background fit wins when held-out calibration allows gain alone.

We checked the influence of each view by [omitting it from the average](imaged-analysis/influence.csv) without retraining. Only one omission changes the winner. Omitting `imG-03-09.npy` would put the per-LED model ahead by 0.84%. All 144 views remain in the primary result. When the new views receive no calibration, both learned models have over four times their calibrated loss, and their errors are within 0.2% of one another.

![Per-ring and overall prediction error](imaged-analysis/prediction.png)

This is one crop with overlapping training splits and shared dark calibration frames. The views do not represent independent scenes. The scores test how well models predict new measurements under a given calibration rule. They cannot establish which reconstructed object is closest to the specimen.

## What happens if we change one detail?

We tested 18 known bar regions in groups 8 and 9. We weakened a fitted sinusoid in each region separately, then repeated the test with its perpendicular component and on blank patches. We also placed a copy of each removed complex pattern in a white region, with either sign. Each number is the percentage change in local prediction error, pooled over regions and views. A positive sign means the edit made the prediction worse.

| Training background | Weaken bars | Perpendicular control | White control | Insert + | Insert − |
|---|---:|---:|---:|---:|---:|
| None | +11.45% | -0.05% | +0.02% | +16.28% | +16.22% |
| Shared by ring | +13.91% | -0.02% | +0.01% | +19.22% | +18.64% |
| Per LED | +12.12% | -0.01% | +0.00% | +19.99% | +19.21% |

**Every model showed the same direction of effect in all 18 regions** after averaging over views, for both weakening and either sign of insertion. That leaves room for errors in the recovered contrast. In the ring model, strengthening the two finest patterns *improved* pooled prediction error by 1.85% and 1.35% respectively. That is directional evidence about these particular edits. There is no independent reference for the correct contrast.

![Local intervention examples and held-out error by feature width](imaged-analysis/details.png)

The image panels show reconstructed intensity on one common scale. The figure uses the positive insertion and a separate half-strength boost. The known chart geometry was used to choose these tests. Real and inserted patterns have different baseline errors. The controls generally have less energy than the fitted bar components. The edited patterns vary in strength with scale. Calibration and the rest of the object were frozen, so this assesses local sensitivity and does not rule out other good explanations after refitting.

## Can we choose six useful additional measurements?

For the ring model, we simulated how much each candidate view should change between two alternatives. We used only training data and candidate geometry for this forecast. We chose one view per ring and then looked up how well the two alternatives predicted the actual data. Each row shows how frequently the unedited reconstruction had lower error on these measurements, averaged over the same 18 regions and four folds per edit.

| Selection rule | Weaken bars | Insert + | Insert − |
|---|---:|---:|---:|
| Uniform random | 78.6% | 93.0% | 93.0% |
| Fixed set for all regions per edit type | 76.4% | 88.9% | 91.7% |
| Align with the pattern frequency axis | 98.1% | 95.9% | 98.3% |
| Learn from the other eight regions with that orientation | 100.0% | 93.1% | 94.4% |
| Maximize predicted change per edit | 100.0% | 97.2% | 97.2% |
| Use all 36 candidate views | 100.0% | 97.2% | 100.0% |

**Orientation alone explains most of the benefit.** A separate six-view choice for each feature recovered the same preference as all 36 views in all 72 bar-weakening tests. A choice based on the other eight features with the same orientation did just as well. The different policies are close on the planted patterns, and angular alignment edges out the model for negative insertions. More varied scenes would be needed to motivate a learned policy.

The six-view policies all use 150 ms extra exposure per question after training with 109 images. Each question can select a different set. The 36-view reference uses 1.242 s. The random baseline averages all 15,552 valid choices per question. The score for ties in axis alignment averages all equally aligned choices. This exploratory replay has no independent test scene.

## Which paper I would write

**Working title — Which details survive a new measurement? Testing local hypotheses in blind inverse problems.**

A reconstruction can predict an entire image well while getting a particular stroke, edge or gap wrong. A reader might care most about that one gap. The proposed output for each feature is one of three decisions. The measurements favor its presence, favor its absence, or leave the question unresolved. The paper should measure how often those decisions are wrong as the algorithm answers more questions.

### A 20-day version

| Days | Work | Decision it enables |
|---|---|---|
| 1–4 | Simulate a diverse set of objects, including text, split lines, corners and irregular texture. Add gain and offset errors, pupil mismatch and noise. Hold out complete objects. Include true and false features, equal-strength edits, deliberately ambiguous pairs and failed reconstructions from the solver itself. | Can a measurement check distinguish truth from the size or visibility of an edit? |
| 5–9 | Fit two versions on training measurements with the feature present or absent. Use a local contrast constraint or an edge template. Let the surrounding object, pupil and calibration adapt in both fits. Match the optimization budget, initialize symmetrically and use multiple starts on a subset. | Could an alternative explanation recover the same fit after compensating elsewhere? |
| 10–13 | Compare the paired loss on new views. Calibrate each alternative on separate support pixels with the same rule. Tune an abstention threshold on development objects. Compare training residual, local contrast, agreement across random starts, and predicted measurement difference without the observed data. | Does the held-out observation add information beyond contrast and sensitivity? |
| 14–17 | Freeze the rule and test on unseen objects and an independently registered [September capture](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/main/20260902-144551-usaf-g9-analog-gain-1). Apply the same test to multi-frame super-resolution with unknown shifts and exposures. | Does the method transfer beyond a single instrument and a single target? |
| 18–20 | Plot the fraction of wrong decisions versus the fraction answered, stratify by feature scale and mismatch, show cases of abstention and confident error, resample independent objects for intervals, and write. | Is there an ML result worth pursuing at [TMLR](https://jmlr.org/tmlr/)? |

I would pause after the first week if the advantage disappears once the two alternatives can refit, or if a visibility-only predictor ranks the mistakes just as well. That outcome would make the next experiment about ambiguity in the solver. A prospective test could use a new acquisition of a custom chart with randomly missing strokes and a sealed design file as ground truth.

### Two other directions

**Choose measurements to resolve a disagreement.** Generate two competing reconstructions from training data alone. Choose a new measurement for which they predict substantially different spatial structure even after allowing plausible brightness corrections. Replay complete sweeps while hiding the unused images. Compare at identical exposure and capture counts against interleaving, angular alignment and coverage sampling. A static 37-LED interleaving already reaches about 95.5% of the nominal Fourier area, but only 51–52% is covered four times, versus 89.1% with all 145 LEDs. Geometry alone cannot establish how accurately one can reconstruct. The six-view test above starts after 109 views and does not demonstrate a six-frame reconstruction.

**Study what the optimizer adds.** Recover the same known scene on increasingly oversampled complex grids and with an explicit Fourier basis limited to the nominal passband. Compare optimizer, initialization and regularization at matched measurement error. Measure whether a false stroke can move or disappear with little effect on the prediction. Verify weakly observed perturbations with actual forward evaluations because a soft pupil and finite crops can make a nominal frequency cutoff misleading. This would connect the essay's image-as-parameters formulation to implicit bias in overparameterized models.

### What to distinguish from earlier work

[Repetti et al.](https://doi.org/10.1137/18M1173629) already test structural hypotheses in imaging with Bayesian uncertainty quantification under convex assumptions. [Favre-Nicolin et al.](https://doi.org/10.1038/s41598-020-57561-2) use withheld diffraction data for validation. [Bian et al.](https://doi.org/10.1364/OL.39.006648) already select illuminations adaptively. [Guan et al.](https://openreview.net/forum?id=XHEhjDxPDl) learn corrections to imperfect measurement models. The opportunity to investigate is whether paired prediction on unseen measurements can give reliable feature decisions when both rival explanations can refit their calibration. Novelty would still need a focused literature review.

[Model fitting and split](imaged-heldout/README.md) · [Local tests and reproduction](imaged-analysis/README.md) · [View-level scores](imaged-analysis/paired_views.csv) · [Intervention results](imaged-analysis/effects.csv) · [Acquisition replay](imaged-analysis/replay.csv)
