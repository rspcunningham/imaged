# Can held-out illuminations tell us when to stop?

[Inspect all 212 reconstructions](checkpoints.html) · [Methods and reproduction](METHODS.md) · [Protocol](protocol.md) · [Prior art](prior-art.md) · [Image interpolation literature](interpolation-art.md)

**The held-out loss reaches a broad plateau.** Optimizing for five times as long reduces matched training error by 4.34% and held-out error by 0.92%. A validation choice fails to improve reliably on a fixed budget. The more consequential result is that a direct average of two nearby training images beats even the best of 53 individually chosen reconstruction checkpoints for 125 of 128 test LEDs.

## What the learning curves show

We extended the four July chart fits to 1,000 full-batch AdamW updates, keeping a separate background for each training LED. Ring 3 and its dark frame are absent throughout. Each fit uses 97 images and withholds 32. These are overlapping fits on one acquisition.

![Training and test prediction over 1,000 updates](learning-curves.png)

Each number is amplitude MSE × 1,000. Lower is better. **Matched training** and **held out** use a common intensity scale and calibration rule. The object and pupil saw every training pixel during optimization. On a new LED, a gain and offset are estimated on 7,744 pixels and then scored on 23,232 other pixels. Four rotations exchange their roles. The optimizer itself uses learned gains and offsets on all training pixels and its own training scale. Only changes within that column are directly comparable.

| Updates | Optimizer loss | Matched training | Held out | Held out vs. 200 |
|---:|---:|---:|---:|---:|
| 0 | 2.1017 | 1.3962 | 1.3962 | +68.61% |
| 50 | 0.6058 | 0.8190 | 0.9080 | +9.64% |
| 100 | 0.5580 | 0.7511 | 0.8504 | +2.69% |
| 200 | 0.5318 | 0.7185 | 0.8281 | +0.00% |
| 500 | 0.5126 | 0.6970 | 0.8199 | -0.99% |
| 625 | 0.5095 | 0.6935 | 0.8196 | -1.03% |
| 1,000 | 0.5041 | 0.6873 | 0.8205 | -0.92% |

The smallest mean error over 53 checkpoints occurs at **625 updates**. At 1,000 it is only 0.10% higher, while the optimizer loss continues downward. Fold 0 shows a mild upturn, fold 1 is still improving at the budget limit, and fold 2 changes very little near its minimum. The pooled minimum is descriptive, since it uses the very views it scores.

| Fold | At 200 | Lowest step | Minimum | At 1,000 | Steps chosen on A and B |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.6837 | 325 | 0.6806 | 0.6881 | 300 and 400 |
| 1 | 0.9045 | 1,000 | 0.8927 | 0.8927 | 450 and 1,000 |
| 2 | 0.9874 | 950 | 0.9683 | 0.9684 | 350 and 1,000 |
| 3 | 0.7369 | 500 | 0.7306 | 0.7327 | 950 and 150 |

## Does the choice generalize to other withheld LEDs?

Choose a checkpoint using 16 withheld angles, then test that choice on the other 16. Exchange their roles within each fold. Every one of the 128 LEDs contributes one test loss. No scores from a test LED enter its choice. Both halves do share a chart and dark references.

| Checkpoint rule | Test loss | Change vs. 200 |
|---|---:|---:|
| Fixed 200 | 0.8281 | +0.00% |
| Choose on other 16 LEDs | 0.8271 | -0.12% |
| Fixed 1,000 | 0.8205 | -0.92% |
| Lowest saved training objective | 0.8205 | -0.92% |
| Sampled moving variance | 0.8205 | -0.92% |

The planned choice beats 200 in four of eight halves and on 73 of 128 LEDs. It costs **0.81% more loss than training for 1,000 updates**. The sampled moving-variance stop never triggered. Its best-so-far checkpoint was 1,000 in all four fits. This is a short-window adaptation, with different sampling and patience from the published method.

![Sensitivity to the validation split and calibration transfer](selection.png)

In [2,048 alternate partitions](tables/partition_summary.csv) preserving the per-ring counts, selection beat 200 in **47.7%** and 1,000 in **2.4%** of replays. The average change versus 200 was effectively zero. This is a sensitivity analysis of the same data. It gives no confidence interval for new acquisitions.

The [calibration comparison](tables/transfer.csv) varies which information is available at selection and scoring. Choosing with support pixels changes loss relative to 200 by −0.12% with the same rule, −0.24% with adjacent training parameters and +0.32% with median training parameters. Choosing by training-ring medians is poor across all three columns. This is preliminary evidence that the calibration assumption can change a decision.

![Differences between scoring policies](controls.png)

Retrospective pooled minima occur at 625 with support calibration, 475 with adjacent fitted gains and offsets, and 90 with the fitted ring median. Dividing each calibrated loss by its own flat-image loss before averaging moves the minimum to 825. Each curve gives a different answer to what should count as a useful prediction.

## Which images drive the average?

| Ring | Images | At 200 | At 1,000 | Change of mean | Median change per LED |
|---|---:|---:|---:|---:|---:|
| All | 128 | 0.8281 | 0.8205 | -0.92% | -1.25% |
| Inner | 20 | 4.2997 | 4.3008 | +0.03% | +0.96% |
| Outer | 108 | 0.1852 | 0.1759 | -5.01% | -1.87% |
| 1 | 8 | 3.3586 | 3.4148 | +1.67% | +1.16% |
| 2 | 12 | 4.9271 | 4.8915 | -0.72% | +0.70% |
| 4 | 24 | 0.4052 | 0.3843 | -5.15% | -1.81% |
| 5 | 36 | 0.1932 | 0.1824 | -5.57% | -3.52% |
| 6 | 48 | 0.0693 | 0.0669 | -3.44% | -1.33% |

From 200 to 1,000 the two largest absolute changes are improvements on `imG-02-01.npy` and `imG-02-02.npy`. If both are removed **from the score only**, the 0.92% advantage of the longer run becomes a 0.14% disadvantage. This is a [post hoc influence check](tables/sensitivity.csv). All retained LEDs count in the main results. The outer-ring improvement stays between 4.34% and 5.42% when any one of those 108 views is omitted.

The change over time and the training gap answer different questions. At 200 the median LED has **5.61% higher** loss when held out than when included in the fit. This rises to **9.10%** by 1,000. Loss is higher out of training for 102 of 128 LEDs at 200 and 118 at 1,000. A few high-loss images can move the average, but the matched gap is also present for a typical LED. See [the per-LED comparison](tables/typical.csv).

![Prediction by ring and by chart region](regions.png)

## What changes in the object?

![Reconstructed chart at four checkpoints and chart diagnostics](objects.png)

The finest bars become more pronounced while the white patch develops more texture. From 200 to 1,000, group 9 response grows from **0.159 to 0.413** and white-patch variation grows from **8.82% to 11.79%**. The held-out prediction loss inside the fine-bar boxes improves by 4.79%, while the white rectangle worsens by 0.23%. Both bar groups reach their lowest local prediction error at step 550. Further increases in reconstructed contrast do not yield better local predictions. Neither the bar response nor white variation measures object error against ground truth.

## A simple prediction that skips reconstruction

![Calibrated image interpolation and per-LED relative errors](neighbors.png)

For each missing angle, take the mean of its two immediate neighbors on the same ring. Both images are in training. Apply the identical gain and offset calibration and score the same pixels as the reconstruction. This achieves **0.5063**, 38.9% below the 200-update reconstruction's **0.8281**. It wins on **125 of 128** individual test captures. Without any pixels from the new view for calibration, the pair gets 0.6445. At 200 updates, the forward model with adjacent training gains and offsets scores 0.9498. The flat baseline with support calibration scores 2.4921.

Even granting the reconstruction a separate [best checkpoint in hindsight](tables/influence.csv) for each test LED, the calibrated pair still wins 125 comparisons and lowers the pooled error by 36.0%. Timing alone cannot account for its advantage.

Moving the pair two LED spacings to either side gives 1.0383. Moving it three gives 1.3038. Averaging every training image on the ring gives 0.8980. The source images available to the direct predictor changed, while the fitted object continued to benefit from the original interleaved split. [Per-view results](tables/neighbors.csv) and [comparisons by ring](tables/neighbor_comparison.csv) are included.

This control predicts a low-resolution sensor image. It has no complex object or phase estimate. Its advantage shows that the benchmark rewards local similarities between views. A score on this task alone cannot certify faithful recovery of fine detail. The exposure-matched dark subtraction also shares spatial errors between nearby images. A common additive term cancels in an uncalibrated linear difference before clipping. Its actual contribution after calibration and the amplitude transform is unknown.

## A tighter experiment for the paper

![Three holdout geometries and the resulting interpolation errors](designs.png)

I would next **withhold two or three consecutive angles at a time**, cycling blocks through the four folds. This keeps the exact counts per ring while removing access to both immediate neighbors together for every test LED. The [prospective splits](tables/proposal_short_blocks.json) preserve 99.10% of nominal frequency coverage versus 99.55% originally. The [quadrant split](tables/proposal_quadrants.json) retains only 88.63%. A large gap would make missing frequency support harder to separate from interpolation difficulty.

I tested the [direct interpolation control](tables/design_summary.csv) on all three designs, linearly weighting the nearest available training images on each side. Its loss rises from 0.5063 to 0.7717 on short blocks, a 52.4% increase. **Only the interleaved design has fitted reconstructions.** Comparing the new baseline with the old reconstruction would use different training sets.

The ML question I would pose is **when does validation on correlated measurements select the wrong reconstruction?** Fit the short blocks, include direct interpolation at the same calibration budget, and measure the cost of the selected checkpoint on simulated objects with known complex fields. Vary angular redundancy, shared versus independent dark errors and calibration drift independently. Compare intensity and phase after accounting for global scale and phase ambiguity. Report the extra object error over the best available iterate. Freeze the rule before using an independent acquisition. The present chart motivates that test and cannot supply its answer.

[McCray et al., Extended Data Fig. 4c](https://arxiv.org/pdf/2511.07795#page=17) already plot training and validation in pixelated electron ptychography. [Wu and Rebeschini](https://doi.org/10.1093/imaiai/iaac024) use held-out measurements to choose a phase-retrieval iterate. [Sun et al., Fig. 1](https://arxiv.org/pdf/2010.08888#page=1) explicitly average neighboring light images. I would avoid a priority claim for any of those individual ideas. The [review](prior-art.md) and [interpolation note](interpolation-art.md) give the specific comparisons and limits of the search.

## Checks and data

- All 512 matched-view scores at step 200 agree with the earlier run to within 0.00003% relative error. The [reference table](tables/reference200.csv) is included.
- The [audit](audit.py) separately recomputes 27,136 held-out mask losses from predictions and calibration coefficients, and checks that the immediate neighbors are training images adjacent in physical azimuth. The independent full-grid simulator checks 120 projections. A further 128 predictions are compared with the earlier run at step 200.
- [One row per LED and checkpoint](tables/scores.csv) · [Per-ring curves](tables/rings.csv) · [All optimizer steps](tables/objective.csv) · [Every fold and checkpoint](tables/folds.csv) · [Paired in-training and withheld scores](tables/paired.csv) · [Choice by test LED](tables/choice_by_led.csv) · [Regional predictions](tables/region_scores.csv)
- The [offline viewer](checkpoints.html) contains all previews and works without a server. The charts are included as PNG and editable SVG. The separate model archive is needed only to use the full-resolution complex fields or recreate predictions without refitting.
