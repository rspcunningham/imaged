# Can alternating attention recover detail that depends on the light direction?

The alternating model produced weaker halos on July and the simulated spirals. Its response to a real change in the finest bars was less faithful than the simpler 1×1 control. The paired experiment shows a second limitation. The measurements tell us which fine pattern is present, yet the reconstructed images change very little when the assigned directions change.

[Explore the first pair](results/explore.html) · [Experimental design](METHODS.md) · [Code and data guide](README.md)

## A test where directions are essential

[Each pair](results/Pairs.png) has two objects that differ in their fine grating. Both yield exactly the same stack of camera frames, the same set of 97 illumination positions and the same radius at each slot. The assignment of directions differs. This is achieved with an ideal sharp aperture, carefully chosen gratings and a symmetric array. All results below are from 128 held-out pairs with distinct illumination layouts. See the [standalone test data](results/direction-128.npz).

A separate classifier with 745 weights, trained on explicit orientation labels, answered correctly on all 256 test objects. It uses only mean and standard deviation of each image and the corresponding two coordinates. Swapping the direction assignments gives 0% accuracy. Repeating the same assignment within every pair gives 50%. Randomly permuting the coordinates averages 49.8%. These figures establish that the side of the frequency plane is easy to identify within this family. The classifier outputs no phase or pixel positions. A separate analytical control that knows the candidate frequencies, background and aperture recovered the full objects with amplitude error below 0.00001.

## What the reconstructors did

| Model | Closer to correct object | Amplitude RMSE | RMSE with swapped labels | Recovered A − B |
|---|---:|---:|---:|---:|
| 1×1, ordinary training | 50.0% | 0.11043 | 0.11044 | 0.016% |
| 3×3, ordinary training | 50.8% | 0.09825 | 0.09828 | 0.041% |
| Alternating, ordinary training | 50.4% | 0.10609 | 0.10610 | 0.005% |
| 1×1, additional pairs | 64.1% | 0.06120 | 0.06179 | 0.513% |
| Alternating, additional pairs | 51.2% | 0.06185 | 0.06186 | 0.017% |

The first three fits used ordinary synthetic scenes only. The last two rows start from copies of the corresponding frozen models. They received 2,048 additional steps on 4,096 separate pairs, using the same pixel-level mean squared error. The orientation labels used for the classifier were never given to the image models. The best possible estimate for a predictor that knows both candidate objects but lacks direction assignments is their average. Its test RMSE is 0.05905.

- A small change can point in the right direction without producing useful image contrast. The adapted 1×1 model correctly orders the two outputs when matched jointly to the two true objects on 128/128 pairs. Judged one output at a time, 164/256 are closer to the right object. Its signed response along the true difference is still only 0.513% of the desired amplitude. Relative to predicting zero change, the mean squared difference error falls by only 0.91%.
- The alternating copy is closer to the right object on 131/256 cases. Its accuracy trails the 1×1 copy by 12.9 percentage points, with a paired bootstrap interval of 8.2 to 17.6 points. This is for a single training seed. It does not establish a general ranking of attention architectures.
- Mixing the direction labels between early attention and final pooling gives a very small early contribution. After training on pairs, the projected response of 0.01654% splits into 0.00064 percentage points from the early layers and 0.01591 from final pooling, up to rounding. Neither is large enough to explain useful image detail.

[Predictions and true differences](results/Difference.png) · [Scores](results/Scores.png) · [Specialized training curves](results/Pair-training.png) · [Test intervals](results/pair_summary.csv) · [Path interventions](results/route_summary.csv) · [Orientation control](results/orientation.json)

## What happened when we returned to the ordinary chart?

Specializing exclusively on the constructed pairs hurt both models. Ring fine-bar error rose from 0.339 to 0.510 for 1×1 and from 0.342 to 0.483 for alternating attention. Spiral error rose from 0.346 to 0.487 and from 0.347 to 0.465 respectively. July halos increased from 16.5% to 38.6% and from 12.3% to 36.5%. July contrast also increased, with a much noisier image. Neither copy used any July training data. These results measure specialization on a narrow distribution. Mixing pairs with ordinary scenes remains untested.

[July before and after extra training](results/July-transfer.png) · [Synthetic transfer](results/transfer_summary.csv)

## Transfer to the ordinary resolution chart

These results use the original 10,000-update checkpoints before any training on ambiguous pairs. See [full ring chart](results/Rings.png), [rotated rings](results/Rotated.png), [spiral](results/Spiral.png), [nominal array](results/Nominal.png), [July](results/July.png) and [finest details](results/Details.png).

| Model | Rings, finest error | Spirals, finest error | Ring rim | Spiral rim | July rim | July finest contrast |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 0.294 | 0.466 | 14.1% | 62.7% | 28.6% | 0.400 |
| Sliding pixel transformer | 0.335 | 0.501 | 12.1% | 46.6% | 17.9% | 0.090 |
| 1×1 control | 0.339 | 0.346 | 7.9% | 19.6% | 16.5% | 0.065 |
| 3×3 per capture | 0.339 | 0.365 | 6.9% | 16.6% | 16.1% | 0.068 |
| Alternating | 0.342 | 0.347 | 6.8% | 11.6% | 12.3% | 0.067 |

The new model improves halo height over 1×1 on 17/24 ring setups and all eight spiral setups. Its fine-bar error is comparable to 1×1. On rings the paired difference is +0.0029 with a 95% bootstrap interval from −0.0020 to +0.0073. On spirals it is +0.0018 with interval −0.0060 to +0.0088. The more informative outcome is the [stripe deletion experiment](results/Tradeoff.png). When a real black stripe in the synthetic object disappears, a faithful reconstruction should brighten its centre by one unit of clear white. Averaged over both orientations, alternating attention makes a less accurate change than 1×1 on all 32 setups. It recovers 51.6% of the ideal change on rings and 61.8% on spirals. The 1×1 model recovers 63.3% and 69.8% respectively.

Changing only the supplied directions has little effect on the alternating model. Its fine error on rings is 0.3420 with correct directions, 0.3429 when shuffled and 0.3412 with 90° rotation. Changing both radius and angle to the original ring slots increases spiral error from 0.3475 to 0.4788. The fixed radial preprocessing also changes in this intervention. On 32 more objects, shuffling angles increases interior amplitude RMSE from 0.064695 to 0.064762. Jointly permuting images and labels changes amplitude by at most 0.0000026 across five crop tests. Integer translations commute with reconstruction exactly in those checks.

The historical fixed-channel models were trained on a larger crop budget and one geometry. The real July comparison uses one field with no high-resolution truth. The three coordinate models have comparable measured contrast there, with no clear recovery of both finest triplets. All confidence intervals are conditional on one model seed and the chosen chart.

[Per setup](results/per_setup.csv) · [Paired differences](results/paired.csv) · [Direction and count tests](results/coordinate_tests.csv) · [Other objects](results/scenes.csv) · [July](results/july.csv) · [Training curves](results/Training.png)
