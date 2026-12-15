# How much do fine features and light positions matter?

All six models use the same continuous-coordinate 1×1 network. A, B and C train on the original objects under rings, random angles at fixed radii and a uniform random disk respectively. D, E and F train on the corresponding layouts with additional fine structures.

**The strongest improvement comes from changing the objects.** Each of the three enriched fits lowers the error on every one of the 24 held-out ring setups relative to its matched baseline. D reduces finest-bar error by 22% relative to A, separates all four gaps in every setup and recovers 77% of the expected brightening when a stripe disappears, up from 41%. E has the smallest error over the whole change patch. D wins on rings and randomized angles, while F wins on disk and spiral layouts.

**July gives a warning.** With the same frozen weights, each enriched model has a higher halo on the measured chart. A to D increases the rim from 11.5% to 22.2%. The small apparent increase in finest-bar contrast changes sign under the alternate chart alignment. Better fidelity on the real instrument remains unconfirmed.

**The coordinate information still has little effect.** Permuting illumination directions at fixed radii changes the average finest-bar RMSE by less than 0.004 for every model and layout family. On rotated pairs with identical measurements, F moves slightly in the right direction, yet even its best projection is only 0.204% of the true change. The deletion and pair tests have different implications. The models respond to a physical difference in the images, but struggle to use direction labels to disambiguate the same images.

![Overview](results/Scores.png)
![Transfer and rotated pairs](results/Transfer.png)

## Training distributions and tests

Each of the six 1×1 networks started with exactly the same weights and received 6,144 AdamW updates with ordinary amplitude MSE. Within each row, targets and order matched byte for byte. Within each column, the illumination positions and backgrounds were identical. The models received no training examples from the paired diagnostic, no difference loss and no July data.

The extra structures touched 91.4% of supervised crops and changed 36.2% of supervised amplitude values. They change feature density and contrast along with spatial frequency. [Methods](README.md) explain all targets, normalization and test splits.

![Training examples](results/Training.png)

## Transfer to the synthetic chart

Each entry is average intensity RMSE at the two finest triplets. Lower is better. Random angles keep the radii from the ring layouts. The random disk redraws both angle and radius.

| Model | 24 rings | 12 angles | 12 disks | 8 spirals | 32 ordinary scenes¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.4117 | 0.4118 | 0.4166 | 0.4164 | 0.0688 |
| B | 0.4062 | 0.4005 | 0.3926 | 0.3856 | 0.0690 |
| C | 0.4818 | 0.4685 | 0.3817 | 0.3598 | 0.0733 |
| D | 0.3208 | 0.3333 | 0.3656 | 0.3517 | 0.0687 |
| E | 0.3367 | 0.3439 | 0.3631 | 0.3494 | 0.0700 |
| F | 0.3690 | 0.3761 | 0.3471 | 0.3270 | 0.0782 |

¹ The final column uses interior amplitude RMSE on separate ordinary objects, in different units from the bar scores.

### Changing only the object distribution on rings

The intervals use matched resamples of whole setups. They describe variability across the tested microscope settings conditional on this training run. They do not include training-seed variability.

| Comparison | Δ error | 95% interval | Lower error |
| --- | ---: | ---: | ---: |
| D-A | -0.0909 | -0.0974 to -0.0842 | 24/24 |
| E-B | -0.0695 | -0.0794 to -0.0596 | 24/24 |
| F-C | -0.1128 | -0.1215 to -0.1042 | 24/24 |
| Mean across three contrasts | -0.0911 | -0.0983 to -0.0834 | 24/24 |

## Removing the middle stripe

The 24 ring layouts use two separate erasures each. We simulated every view again and measured the change at the former centre stripe. The ideal response is +100%. Reversals count cases that moved in the wrong direction. Error over the entire change patch also penalizes spurious changes outside the stripe.

| Model | Vertical | Horizontal | Reversals V / H | Change RMSE | Gaps out of 4 | Ring rim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | +39.0% | +42.6% | 0 / 0 | 0.4016 | 2.79 | 12.8% |
| B | +34.5% | +32.9% | 0 / 0 | 0.3725 | 2.50 | 10.9% |
| C | +26.0% | +26.7% | 1 / 1 | 0.4742 | 0.92 | 21.8% |
| D | +78.3% | +76.1% | 0 / 0 | 0.2770 | 4.00 | 16.2% |
| E | +68.6% | +69.6% | 0 / 0 | 0.2722 | 4.00 | 15.1% |
| F | +35.2% | +40.4% | 0 / 0 | 0.3210 | 3.67 | 14.3% |

![Stripe results](results/Deletion.png)

## Rotated pairs

Each angle reuses the same 128 pairs. The numbers below project the reconstructed amplitude difference onto the true difference. Identical outputs score zero and perfect recovery scores 100%.

| Model | 0° | 22.5° | 45° | 90° |
| --- | ---: | ---: | ---: | ---: |
| A | -0.0437% | -0.0723% | +0.0001% | -0.0402% |
| B | -0.0167% | -0.0167% | +0.0001% | -0.0163% |
| C | +0.0267% | -0.0168% | +0.0017% | +0.0284% |
| D | +0.0045% | -0.0366% | +0.0032% | +0.0094% |
| E | +0.0076% | -0.0005% | -0.0034% | +0.0061% |
| F | +0.1927% | +0.0457% | +0.0190% | +0.2043% |

F recovered a small but consistent component of the correct change. If given both outputs and both targets, the lower-error assignment was the right one on 91.4%, 80.5%, 82.8% and 93.0% of pairs respectively. This diagnostic cancels the error that both outputs have in common and only checks the sign of the projected change. Scoring each output against the two targets individually gave 49.6% to 51.6% across all conditions and angles.

![Pair diagnostics](results/PairScores.png)

## July, without retraining

The halo estimate averages three exterior edges. Contrast is the first harmonic at the expected finest spacing. The two registrations give a check on how the region was chosen. Neither provides high-resolution ground truth.

| Model | July rim | Contrast, bright-field alignment | Contrast, alternate alignment |
| --- | ---: | ---: | ---: |
| A | 11.5% | 0.0829 | 0.0814 |
| B | 15.0% | 0.0675 | 0.0718 |
| C | 13.9% | 0.0336 | 0.0368 |
| D | 22.2% | 0.0937 | 0.0792 |
| E | 24.6% | 0.0665 | 0.0758 |
| F | 18.4% | 0.0592 | 0.0489 |

![July](results/July.png)
![Finest bars](results/Details.png)

### Full synthetic patterns

Each figure shows the first setup in the indicated test family. The captions in the figures are scores for that particular setup. The tables above average whole families.

![Chart on Rings](results/Rings.png)

![Chart on Angles](results/Angles.png)

![Chart on Disk](results/Disk.png)

![Chart on Spiral](results/Spiral.png)

![Chart on Turned](results/Turned.png)

![Chart on Nominal](results/Nominal.png)

[Training curves](results/Curves.png) · [Pair images](results/Rotation.png) · [Setup scores](results/per_setup.csv) · [Effects](results/effects.csv) · [Direction tests](results/rotation_summary.csv) · [Deletion results](results/axis.csv) · [July](results/july.csv)
