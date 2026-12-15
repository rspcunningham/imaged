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
