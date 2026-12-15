# Does an explicit encoding of orientation fix the 45° failure?

**The model uses the new sign information. It still reconstructs almost the same thing for both assignments at 45°.** The clearest evidence comes from flipping just one feature at inference. The small component of the output that agrees with the true change reverses. There is no convincing gain in fine detail on the chart.

[Design, controls and reproduction](README.md) · [Architecture](quadratic.py) · [Scores by angle](results/primary_summary.csv) · [Paired effects](results/direction_effects.csv)

## The test

Two different objects produce the same stack of 97 camera images when the light directions are reassigned. Both objects use the same set of directions, and each reading keeps its distance from the centre. Only its direction can identify the correct fine pattern. At 45°, even the absolute values of the two coordinate components stay fixed. The model has to use signs.

The additional inputs are x² − y² and 2xy, computed from each light's existing scaled coordinates. The first is sensitive to swapping x and y. The second changes sign under a reflection across either axis. This costs 128 additional parameters. We continued four models from the same disk and fine feature checkpoint for 2,048 updates each. Each one saw the same ordered examples as its previous control. The starting predictions and losses matched. Training mixed 1,024 ordinary scenes with 4,096 continuously rotated pairs. Each fit used one seed.

![Rotating the same 128 pairs together with their lighting patterns](results/Angles.png)

## How much of the correct change comes through?

The first four percentages measure the component of the predicted difference along the true difference, relative to the true amplitude. Identical predictions score zero. The last two columns distinguish the direction of the change from whether each reconstruction is closer to the correct target. The former can reveal a tiny systematic response. The latter is the more demanding test here.

| Training | 0° | 22.5° | 45° | 90° | Positive changes at 45° | Individual accuracy at 45° |
|---|---:|---:|---:|---:|---:|---:|
| F · Starting model | 0.19% | 0.05% | 0.019% | 0.20% | 106/128 | 50% |
| T · Symmetric, original | 97.48% | 67.84% | 0.071% | 97.14% | 110/128 | 50% |
| Q · Symmetric, signed | 98.24% | 70.12% | 0.304% | 97.88% | 123/128 | 50% |
| U · Disk, original, image loss only | 0.54% | 0.13% | 0.036% | 0.55% | 125/128 | 50% |
| N · Disk, signed, image loss only | 0.57% | 0.10% | 0.120% | 0.58% | 128/128 | 50% |
| V · Disk, original | 79.33% | 52.11% | 0.043% | 79.09% | 107/128 | 50% |
| A · Disk, unsigned product | 79.66% | 52.78% | 0.041% | 79.38% | 108/128 | 50% |
| D · Disk, signed | 79.51% | 52.83% | 0.072% | 79.20% | 112/128 | 50% |

All continuations use the image and difference losses unless marked otherwise. “Unsigned” replaces only the new product with its absolute value. The original signed coordinates remain available in every fit.

* Adding the two features to the symmetric model gained 0.234 percentage points at 45° with a 95% paired bootstrap interval of 0.211 to 0.257 points. With disk training the gain was 0.029 points. The signed disk model beat the same-size unsigned control by 0.032 points. Intervals across pairs do not capture variation across training runs.
* On fresh, continuously rotated symmetric pairs, recovery went from 63.13% to 64.22%. Scrambling coordinate signs brought the latter down to 63.16%. On fresh disk pairs it went from 60.70% to 60.94%, with 61.04% for the unsigned control. The impressive average hides the very weak response near 45°.
* The disk model trained only with image loss moved in the right direction on 128 of 128 pairs at 45°. Its recovered amplitude was just 0.120%. Direction alone can make a very weak reconstruction look successful.

![One held-out pair at three angles, with aggregate scores](results/Examples.png)

[Fresh rotations](results/fresh_summary.csv) · [Sign randomization](results/sign_effects.csv) · [Scaling calculation](results/response.csv)

## What the network uses

![Response by layer and effect of changing one coordinate feature](results/Inside.png)

In the symmetric model Q, 123 of 128 changes had positive alignment at 45°. Zeroing 2xy reduced that to 104. Reversing only this term reduced it to 9 and turned the mean projected recovery negative. At 0°, zeroing 2xy left recovery almost unchanged at 98.25%. Zeroing x² − y² reduced it to 80.26%. The manipulated features can be inconsistent with the original coordinates, so this is a sensitivity test.

**Would amplifying the response suffice?** Even the best single multiplier chosen with the 128 ground truths reduces squared error on the predicted difference by just 0.503% relative to predicting zero change. The unscaled reduction is 0.425%. Across all pairs the cosine similarity between the predicted and true changes is 0.071 at 45° and 0.915 at 0°. We calculated the least-squares multiplier as the inner product of predicted and true changes divided by the squared length of the prediction. This is a post hoc upper bound for a shared scalar, with no modification to deployed outputs.

For Q, the RMS response to the changed assignment at 45° relative to 0° is 24.1% after coordinate encoding, 5.3% after pooling the lights and 4.0% at the output. It is worth testing what can be decoded before and after pooling. Response size alone cannot identify where the model loses usable information.

[Interventions](results/intervention_summary.csv) · [Layer measurements](results/stage_summary.csv)

## What happens on a resolution chart?

Each synthetic value below averages 24 held-out ring setups. Lower error is better. The deletion test removes one stripe and regenerates all captures. A perfect response brightens the missing stripe by 1 and leaves the rest of the patch alone. The July measurements use frozen weights on 97 captures, excluding ring 3. Contrast measures the magnitude of the signal at the expected bar spacing under the existing bright-field registration. July lacks a high-resolution reference.

| Model | Finest intensity RMSE | Gaps out of 4 | Synthetic rim | Deleted stripe brightening | Change patch RMSE | July rim | July contrast |
|---|---:|---:|---:|---:|---:|---:|---:|
| F | 0.3690 | 3.67 | 14.3% | 0.378 | 0.321 | 18.4% | 0.0592 |
| T | 0.4908 | 1.25 | 9.8% | 0.421 | 0.451 | 20.5% | 0.0556 |
| Q | 0.4937 | 1.33 | 10.9% | 0.444 | 0.454 | 21.0% | 0.0571 |
| U | 0.3981 | 3.75 | 21.4% | 0.303 | 0.369 | 22.4% | 0.0665 |
| N | 0.3992 | 3.71 | 21.1% | 0.306 | 0.370 | 22.3% | 0.0674 |
| V | 0.4847 | 1.33 | 8.1% | 0.464 | 0.440 | 17.7% | 0.0853 |
| A | 0.4857 | 1.25 | 8.1% | 0.463 | 0.442 | 17.1% | 0.0853 |
| D | 0.4856 | 1.25 | 8.2% | 0.466 | 0.443 | 17.3% | 0.0853 |

The signed symmetric model had slightly larger fine-bar error on all 24 ring setups than its original control. Adding the signed terms to the disk model also increased mean fine-bar error, by 0.0010. The model before paired training still had lower fine-bar error and lower deletion error. The disk model with difference loss brightens the erased region more strongly but also changes its neighbours. The July halo moved in opposite directions in the two comparisons, each by under half a percentage point.

![Fine detail and changes in response to removing a stripe](results/Details.png)

![Full comparison on an unseen ring layout](results/Rings.png)

![Full comparison on an unseen disk layout](results/Disk.png)

![July without retraining](results/July.png)

[All layouts](results/summary.csv) · [Paired chart effects](results/effects.csv) · [July scores](results/july.csv) · [32 other scenes](results/ordinary.csv) · [Order and translation checks](results/checks.csv)
