# What drives the bright rim?

[Experiment to identify the source](EXPERIMENT.md) · [Data and reproduction](REPRODUCE.md) · [Gain trajectories](drift.png)

**One contributor is the freedom to change the brightness of outer-ring measurements during the fit.** I intervened on that parameter while keeping the observed data and optimizer history fixed. The rim grew more slowly. It continued to grow, and the underlying reason the model prefers a distorted edge remains open.

![Effect of gain freedom and of changing only the rim](edge-test.png)

## A controlled comparison on real data

The four original fits use one July resolution chart and exclude all of ring 3, including its dark reference. The quoted peak is the average of three edge peaks measured relative to the white-patch mean of each reconstruction. At step 200 in fold 0 the peak was 33.47% above white.

I replayed fold 0 up to 200 updates from the original data. I froze only the 81 fitted gains for training LEDs in rings 4–6. I continued optimizing the field, pupil, inner gains and all backgrounds. At step 400 I copied the complete model and optimizer state. One copy kept the gains frozen and the other let them move for another 100 steps. The original free run is the comparison for the full period. The two copies after 400 give a direct intervention with identical starting states.

| Fold 0 at step 500 | Peak above white | Trough below white | Training MSE | Held-out MSE | Outer LEDs, group 9 MSE |
|---|---:|---:|---:|---:|---:|
| Free throughout | 50.22% | 30.67% | 0.49214 | 0.68190 | 0.41927 |
| Frozen from 200 | 43.93% | 28.86% | 0.49357 | 0.67911 | 0.40074 |
| Frozen at 200, released at 400 | 47.28% | 29.59% | 0.49245 | 0.68037 | 0.41053 |

Losses are amplitude MSE × 1,000. The global held-out score uses all 32 test LEDs in this fold. The group 9 score uses the six fine-bar rectangles on 27 withheld outer LEDs. The starting gain freeze reduced the subsequent increase by 6.29 percentage points out of 16.75, or 37.5%. It reduced the peak at each sampled edge. At 400, both branches were at 41.67%. Over the next 100 steps, the peak rose 2.26 points with gains held and 5.61 after release. The latter is 2.49 times as much growth. These comparisons quantify the effect of an optimization choice on one trajectory. They do not estimate what fraction of a physical artifact comes from the LEDs.

With gains held, final training loss was 0.29% higher than in the original continuation. Held-out error on the finest bars under outer LEDs was 4.42% lower, but held-out error in the three edge neighborhoods was 0.23% higher. Neither variant establishes a correct reconstruction. [All branch metrics](tables/fold0.csv) · [Held-out scores](tables/fold0_scores.csv)

## Why it can keep growing

A simplified camera prediction is `g_i |A_i z|² + b_i`, with a complex object z, the view-specific optical operator A, gain g and offset b. If a set of views mainly measures one frequency band, increasing the field there by a factor c and lowering those gains by about 1/c² can have little effect on their predicted intensities. Pupil overlap, interference and constraints on the field break that symmetry. This is a possible weakly constrained direction, not a demonstrated exact ambiguity. A global brightness change by itself cannot explain increasing peak-to-white ratios.

For the original four fits, the mean ratio of ring 6 gain to the mean gain of the center and rings 1–2 dropped from 0.735 at 200 to 0.339 at 1,000. The mean raw edge peak rose from 0.386 to 0.478 in the fitted units and white intensity fell from 0.300 to 0.278. The magnitude of the dark trough also grew, from 22.1% to 37.9% below white. These raw units have a scale ambiguity. The increase cannot be explained only by changing the white normalization. A smooth Fourier taper above the nominal synthetic aperture of the complex object left pronounced overshoot (29.5% at 200, 79.6% at 1,000). A simple deletion of frequencies outside that nominal radius does not remove it. Filtering can itself change edge shape.

![Original overshoot and normalized gain trajectories](drift.png)

## What the test images say about the rims

I reduced only the part of the field amplitude above the white reference in the same three exterior strips. The local edit preserved phase, the rest of the object and the pupil. Test gain and background were recalibrated on separate pixels for every variant. This asks whether that particular solution relies on its rim. It differs from asking whether the data require a rim after other parameters can adapt.

| Step 1,000 edit | Held-out edge loss change | Full training loss change |
|---|---:|---:|
| Reduce excess amplitude by 10% | +0.023% | +0.00293% |
| Reduce by half | +1.975% | +0.06402% |
| Reduce all the way to white | +8.323% | +0.24508% |

The full removal hurt local held-out prediction in all four folds, ranging from 4.76% to 15.14%. The half edit gave opposite answers on different rings. It improved ring 2 by 1.60% and ring 6 by 0.98%, but worsened ring 1 by 7.28% and ring 4 by 6.11%. The pooled change is a ratio of pooled losses, not a mean of percentages. These local edits affect a small fraction of the object. The small global loss change alone cannot prove a lack of information.

Across the **unedited** trajectories, training loss in the three edge neighborhoods fell 5.85% between 200 and 1,000, while held-out edge loss rose 1.43% on average. One fold improved, three worsened. The direction of this trend and the cost of deleting the final rim can coexist. When all pixels of the object were allowed to adjust in the earlier TV and transmission-limited refit, peak overshoot dropped from 71.75% to 10.82% and held-out edge loss fell from 0.79259 to 0.78851 (−0.52%). That separate refit changed more than the rim. It also left a dark trough and worsened some bar predictions. The data can accommodate quite different shapes. Suppressing one symptom is an insufficient test of recovery.

[Local edit data](tables/probe_test.csv) · [By ring](tables/heldout_by_ring.csv) · [Full training scores](tables/training_full.csv) · [Comparison with the refits](tables/refitted_edges.csv)

All results are exploratory. The four folds overlap and share one previously studied acquisition. The three edges were selected visually in the preceding analysis. The gain intervention used fold 0 only, chosen to match the published example images in the earlier notes. No independent complex-field reference is available for this measurement.
