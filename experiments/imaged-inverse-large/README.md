# Learning the inverse on a larger image distribution

The expanded model resolved all four gaps in the two finest patterns on the original synthetic chart. The average false halo fell to **5.7%**, compared with 25.3% for the original network. At equal update counts, the narrower training distribution gave a similarly small halo but distorted the fine patterns. A low halo score alone can hide a serious reconstruction failure.

![Network outputs and scores](comparison.png)

## What changed

The same 115,552-parameter network took 97 simulated camera frames and predicted the object amplitude in one pass. I trained it on 2,048 scenes, 256 from each of [eight families](training.png). These include irregular textures, varied transmission, phase changes, curved filaments, thin lines and gratings. Some edges carry genuine bright rims. The chart itself stayed out of training. The repeated stripe generator used two or four through seven lines to avoid directly templating the three bars. Partial crops can still contain three lines.

All reported chart scores use the same noiseless July geometry, with ring 3 excluded. Each training run has a fixed update budget. There is no image-specific fitting in the table below.

| Training images | Updates | False halo ↓ | Genuine rim (target 18%) | Finest gaps out of 4 | Finest intensity RMSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 80 | 2,000 | 25.3% | 43.4% | 1 | 0.469 |
| First 80 new | 2,000 | 14.5% | 31.2% | 4 | 0.286 |
| All 2,048 new | 2,000 | 10.0% | 30.2% | 4 | 0.296 |
| Original 80 | 10,000 | 4.6% | 19.1% | 3 | 0.489 |
| All 2,048 new | 10,000 | 5.7% | 21.9% | 4 | 0.253 |

At 2,000 updates, even a small subset drawn from the new distribution resolved the three-bar structures. The extra images reduced the halo further, while the first 80 new scenes gave a slightly lower bar error. This subset was an exploratory follow-up. It points to the training examples as a major contributor. It cannot isolate which particular ingredient helped, and each condition used one seed.

At 10,000 updates the expanded distribution gave **48.4% less error on group 9.3** than the original distribution. The difference is easy to see in the [profiles](profiles.png) and [whole chart](chart.png). The count only asks whether a gap is brighter than its two neighboring bars, so it can miss bent or misplaced structures. The pixel error also penalizes shape and brightness. The expanded model still over-brightens the gaps. Their four center averages are 118%, 112%, 106% and 130% of true white.

## Does the reconstructed detail follow the measurements?

I removed the middle bar from one pattern at a time, regenerated all the input measurements and ran the frozen network again. For the large 10,000-update model the middle of the vertical pattern went from 0% to 101.7% of white. In the horizontal pattern it went from 0% to 92.5%. The ideal transition is 0% to 100%. Nearby bar and gap centers also changed by about 8 and 11 percentage points on average. This establishes sensitivity to the changed data for these two examples.

![Middle bar deletion](deletion.png)

I also moved the simulated chart through all 16 alignments within one camera pixel. The larger network recovered every gap in all 16 positions at 10,000 updates, including under a stricter 20%-contrast test. Its false halo ranged from 4.3% to 6.0%, averaging 5.4%. These are translated copies of one chart.

## What remains wrong with the halo?

The trained network responds to a genuine bright rim but puts too much of that brightness near the edge. The true mean profile peaks seven pixels from the first exterior pixel. The expanded model’s mean peaks two pixels out. Removing the real rim and generating new measurements reduces its output at the intended peak by 12.7 percentage points versus the intended 18. The total change integrated over the first 14 pixels is 99.4% of the correct amount. This is a spatial error even when the net amount looks accurate.

![With and without the real shoulder](rims.png)

A separate issue is visible at the outside of the frame. The outer 24 pixels, one network receptive radius, cover 16% of the field but account for 79% of the direct expanded model’s squared amplitude error. Training scores only the patch interiors. Full-chart evaluation includes this border. The phase-only square also has visible intensity artifacts. See [errors by region](field_by_region.csv).

## Independent scenes

On [64 other images](independent_summary.csv), eight per new family, the expanded network reduced whole-field amplitude RMSE from 0.0707 to 0.0675 at 2,000 updates. It won on 56 of 64 scenes. At 10,000 updates it won on only 29 of 64. The average was 0.0656 versus 0.0650 for the original 80. Repeated stripes and mixed patterns improved. Texture and graded transmission got worse.

A follow-up [split by location](independent_region_summary.csv) showed lower average error in the interior (0.0432 versus 0.0514) and higher error at the outside (0.1289 versus 0.1094) at 10,000 updates. The 24-pixel boundary was chosen after inspecting the chart, based on the network’s receptive radius. The primary numbers include the full field.

## A second pass with the original simulator

After predicting the chart in one pass, I used the result to initialize 1,000 direct gradient steps against the original 97 views. This comparison grants the fitter the correct simulated phase. The 32 withheld views only enter scoring.

![Reconstruction after direct fitting](refinement.png)

The expanded model’s halo went from 5.7% to 4.5%, and whole-field amplitude RMSE dropped from 0.0592 to 0.0290. The finest bar error was essentially unchanged, 0.253 to 0.254. The error on the withheld camera views dropped from 3.86 × 10⁻⁵ to 9.78 × 10⁻⁹ in square-root intensity MSE. The remaining excess brightness between bars survives a very close measurement fit.

Starting from the 80-scene network gives a useful warning. After refinement its withheld camera error is even smaller (4.46 × 10⁻⁹) and the halo is similar (4.7%). Its finest-bar error is much larger (0.415), and the bars are visibly distorted. On this chart, choosing between these reconstructions by held-out camera loss alone would favor the worse reproduction of the bars.

The same optimizer starting from a smooth image gives an 18.8% halo and 0.340 finest-bar error, with 1.47 × 10⁻⁸ withheld camera error. This shows that, for this chart and budget, the simulator admits a much better reconstruction than the smooth start reached. It leaves open whether those remaining details are identifiable and whether the effect transfers to a real system.

## Files

- [Numerical scores](scores.csv) and [per-bar levels](bars.csv)
- [Middle-bar deletion](deleted.csv), [paired rims](paired_summary.csv) and [placement test](placement_summary.csv)
- [Main checkpoint](large_long_10000.pt) and [predicted amplitude](large10.npy)
- [Original comparison plan](design.md) and [methods and reproduction](reproducibility.md)
