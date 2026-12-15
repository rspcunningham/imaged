# Does the extra loss teach a network to use illumination direction?

**Yes, within the paired training family. Transfer is the problem.** The two networks make accurate, direction-dependent changes on unseen paired layouts. Both lose that ability after a 45° rotation, and both make larger errors on the finest bars under every held-out ring setup. See [the next experiment](PROPOSAL.md) and [protocol](README.md).

## Four matched continuations

The 1×1 model has 104,984 parameters. The alternating model has 109,412. Each starts from its own 10,000-update checkpoint. Each of the 2,048 new updates contains four ordinary crops and two complete pairs. Every arm sees exactly the same bytes, including coordinates and targets. Plain trains with pixel MSE only. Extra adds the squared error in the reconstructed A − B difference with λ = 4. There is one training run per arm and the final checkpoint is used throughout.

## Same images, different light assignments

![Example pair](results/Pairs.png)

All 128 test layouts are unseen. Counting each object separately gives 256 choices. Recovered change is the component of the predicted A − B along the correct change. Error reduction also penalizes spurious changes and uses identical predictions as zero. Image RMSE measures the entire amplitude prediction. A model forced to give the same answer twice cannot do better than 0.05905 even if it knows both targets.

| Model | Loss | Closer to correct object | Recovered change | Difference error reduction | Image RMSE |
|---|---|---:|---:|---:|---:|
| 1×1 | Plain | 126 / 256 | 0.003% | −0.005% | 0.06352 |
| 1×1 | Extra | 256 / 256 | 94.18% | 94.35% | 0.03159 |
| Alternating | Plain | 127 / 256 | 0.012% | 0.005% | 0.06364 |
| Alternating | Extra | 255 / 256 | 92.49% | 93.58% | 0.03134 |

Relative to the matched controls, recovered change increased by 94.2 percentage points for 1×1 (95% paired bootstrap interval 91.6 to 96.7) and 92.5 points for alternating (89.7 to 95.2). The average of the two reconstructed images got slightly worse. Midpoint RMSE increased from 0.0234 to 0.0283 and 0.0237 to 0.0275. For the alternating model, swapping assignments at different stages attributes 6.1 points of its 92.5% response to the early blocks and 86.3 to final pooling. These are inference interventions, with possible interactions between paths.

![Validation](results/Validation.png)

## A direction the networks miss

Every paired test example reused a fine wave-vector pair seen during training, although phases, amplitudes and layouts vary. Six of the 128 have a new combination of fine and reference frequencies. We therefore rotated each test object and its lights together and regenerated measurements analytically with the same camera grid. The paired images stayed bit-identical and every wave that previously passed the pupil still passed. This extra check uses the same frozen checkpoints.

![Rotation test](results/Rotations.png)

| Rotation | 1×1 extra, recovered change | Alternating extra, recovered change | 1×1 / alternating correct |
|---|---:|---:|---:|
| 0° | 94.18% | 92.49% | 100% / 99.6% |
| 22.5° | 59.22% | 56.57% | 87.5% / 87.1% |
| 45° | 0.008% | 0.006% | 50% / 50% |
| 90° | 94.13% | 92.52% | 100% / 99.6% |

The 22.5° and 45° versions both use fine frequencies off the integer grid of the paired training data. At 45° the two assignments have exactly the same absolute x and y coordinates for every light. All 2,136 changes across the 128 pairs flip just one sign. Randomly permuting the signs within each group of equal coordinate magnitudes in the original test still retained 92.4% and 91.7% projected response. Even a global swap of the x and y metadata retained 76.5% and 81.5%. This supports a shortcut based on how images group by axis. These probes cannot prove the internal algorithm. In particular, absolute direction, spatial pattern and the coordinate distribution also change under a physical rotation.

## Full charts

The captions in each figure describe that setup. The table gives means across setups. Lower synthetic bar RMSE is better. A halo of 0% is ideal at a plain edge. July contrast measures the strength of the pattern near the expected spacing, with no guarantee that stripes land in the right places.

| Model | Loss | Ring bar RMSE | Ring rim | Spiral bar RMSE | Spiral rim | July rim | July contrast | Ordinary interior RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1×1 | Plain | 0.364 | 8.3% | 0.370 | 21.6% | 17.4% | 0.087 | 0.0647 |
| 1×1 | Extra | 0.458 | 9.2% | 0.392 | 17.5% | 20.9% | 0.083 | 0.0691 |
| Alternating | Plain | 0.372 | 8.7% | 0.376 | 18.5% | 13.7% | 0.069 | 0.0649 |
| Alternating | Extra | 0.423 | 7.7% | 0.368 | 12.4% | 18.7% | 0.147 | 0.0686 |

Both networks with extra loss had worse fine-bar error on all 24 rings and worse interior error on all 32 other objects. The ring error increases were 0.095 (95% interval 0.089 to 0.099) and 0.050 (0.042 to 0.058). With the alternating model, average whole-chart amplitude RMSE actually fell from 0.0748 to 0.0715. This metric missed the damage to the fine detail. The alternating model's small improvement on eight spiral layouts was uncertain (change −0.0085, interval −0.0179 to +0.0036). These intervals condition on a single training seed.

On rings the original checkpoints scored 0.339 and 0.342. The previous continuation using only paired inputs and plain MSE gave 0.510 and 0.483. Mixing ordinary scenes retained substantially more fidelity, but none of the new arms matched the original fine-bar error. The previous pair-only July rims were 38.6% and 36.5%. Historical comparisons also differ in sample count and the training mix.

![Synthetic rings](results/Rings.png)
![Synthetic spiral](results/Spiral.png)
![Real July](results/July.png)
![Finest detail](results/Details.png)

## Removing a stripe

![Deletion test](results/Deletion.png)

For the horizontal triplet, the middle should brighten by 100% of white after erasure. The mean change went from +34.0% to −9.1% for 1×1 and from +32.9% to −2.4% for alternating. It went the wrong way in 22 and 14 of 24 setups respectively, compared with zero reversals for either plain model. In the vertical triplet it improved from +34.4% to +40.2% and from +33.9% to +36.5%. The triplets occupy different parts of the chart, so this contrast alone does not isolate orientation. The rotation test above supplies a separate check.

## Additional material

[Training errors](results/Learning.png) · [Nominal chart](results/Nominal.png) · [Rotated array](results/Rotated.png) · [Pair statistics](results/pair_summary.csv) · [Pair effects](results/pair_effects.csv) · [Chart effects](results/chart_effects.csv) · [Stripe removal](results/axis_summary.csv) · [July](results/july.csv) · [Methods](README.md)
