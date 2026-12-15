# Learning direction from rotated pairs

[Session recap](SESSION.md) · [Methods](README.md) · [All model scores](results/summary.csv) · [Effects with intervals](results/effects.csv)

**Continuous rotations help at some angles and still leave a pronounced failure around 45°.** On symmetric pairs T recovers 97.48% at 0°, 67.84% at 22.5°, 3.11% at 42° and 0.071% at 45°. At 45° its two outputs are individually closer to the correct object only half the time. Adding random light positions in V leaves the 45° response at 0.043%. At 0° L produces more accurate differences than T by the total error measure, even though T has a larger projection.

**The coordinates give a clue.** At 45° every one of the 2,136 reassigned lights changes one sign while preserving both coordinate magnitudes. On 128 fresh pairs at continuously random angles, T recovers 63.13% with the real coordinates and 62.20% after randomly flipping signs. V recovers 60.70% on fresh disk layouts versus 60.52% after flipping signs. The disk change is −0.17 percentage points (95% paired interval −0.77 to +0.42). Individual cases can move more. These average effects are consistent with heavy reliance on unsigned coordinates. They cannot identify the internal algorithm. A calibrated analytical control with access to both candidate frequencies, the reference frequencies, background and cutoff recovered every 45° target to within 0.0000001 in amplitude.

**Training layout matters.** Rotating the original symmetric pairs raises mean projected recovery on fresh symmetric layouts by 8.82 percentage points, with a 95% paired interval from 7.02 to 10.73 points. Moving from T to V improves recovery on fresh disk layouts by 19.35 points (15.83 to 23.10), but reduces it on symmetric layouts by 15.01 points (13.31 to 16.79). The corresponding difference error reduction on fresh symmetric pairs is about 62% for both L and T. The larger projection from rotating pairs does not imply a comparable improvement in fidelity.

**Better discrimination on pairs comes at a cost on the chart.** Adding difference loss increased finest-bar error on all 24 ring setups for each of the three matched comparisons. For random disk pairs, U to V raised ring error from 0.398 to 0.485. The starting checkpoint F was at 0.369, and the equally long ordinary continuation O stayed near 0.369. F resolved 3.67 of four gaps on average and V resolved 1.33. The smaller halo with V coincides with loss of resolution. The erased stripe centre brightened by 46% of white with V versus 38% with F, while the error across the entire changed patch rose from 0.321 to 0.440. On randomized disk test layouts even the centre response fell, from 62% with F to 51% with V.

**July remains inconclusive.** The rim fell slightly from 18.4% for F to 17.7% for V. The periodic signal at the finest spacing rose from 0.059 to 0.085. A stronger periodic signal can represent displaced features or texture, and resolving the expected three bars is still difficult by eye. There is no real high-resolution reference. I would retain F as the baseline for future chart comparisons.

![Overview](results/Overview.png)

## 1. Symmetric layout, held-out pairs

Every model starts with F. O gets ordinary scenes only. P and L keep the paired orientation fixed. R and T rotate the pairs continuously. U and V also draw new paired positions across the disk. Δ adds difference loss to ordinary reconstruction loss. Each loss comparison uses identical training inputs.

The first four scores measure the projected change along the true difference. Exact predictions score 100%. Identical predictions score zero. Correct choice scores individual outputs against both targets, with chance at 50%. Error reduction also penalizes unrelated changes, relative to returning the same image twice.

| Model | 0° | 22.5° | 45° | 90° | 45° correct | 45° error reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F · Initial F | 0.19% | 0.05% | 0.02% | 0.20% | 50.00% | 0.03% |
| O · Scenes only | 0.11% | -0.00% | 0.02% | 0.13% | 50.39% | 0.03% |
| P · Fixed | 1.52% | 0.64% | 0.02% | 1.56% | 50.00% | 0.03% |
| L · Fixed + Δ | 93.88% | 55.23% | 0.00% | 93.69% | 49.61% | -0.01% |
| R · Rotated | 0.46% | 0.11% | 0.04% | 0.48% | 50.00% | 0.06% |
| T · Rotated + Δ | 97.48% | 67.84% | 0.07% | 97.14% | 50.00% | 0.10% |
| U · Disk pairs | 0.54% | 0.13% | 0.04% | 0.55% | 50.00% | 0.07% |
| V · Disk pairs + Δ | 79.33% | 52.11% | 0.04% | 79.09% | 50.00% | 0.07% |

![Angle scan](results/AnglesTest.png)

![Reconstructed differences](results/Rotation.png)

[17 angles](results/angle_summary.csv) · [Pair accuracy, gain, errors and intervals](results/rotation_summary.csv) · [Matched contrasts](results/pair_effects.csv)

## 2. Generalization to new objects at random angles

The same 128 fresh object pairs are rendered under both layouts. Scrambling flips coordinate signs at random while retaining the radius of each light. The last two columns use the true coordinates.

| Model | Symmetric | Scrambled | Disk | Scrambled | Sym. error reduction | Disk error reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F · Initial F | 0.12% | 0.11% | 0.15% | 0.11% | 0.19% | 0.20% |
| O · Scenes only | 0.08% | 0.07% | 0.06% | 0.03% | 0.10% | 0.02% |
| P · Fixed | 0.91% | 0.91% | 0.61% | 0.57% | 1.22% | 0.57% |
| L · Fixed + Δ | 54.31% | 53.95% | 35.23% | 35.52% | 62.48% | 39.45% |
| R · Rotated | 0.28% | 0.27% | 0.21% | 0.14% | 0.38% | 0.19% |
| T · Rotated + Δ | 63.13% | 62.20% | 41.34% | 41.86% | 62.35% | 37.29% |
| U · Disk pairs | 0.31% | 0.29% | 0.38% | 0.33% | 0.50% | 0.59% |
| V · Disk pairs + Δ | 48.12% | 48.24% | 60.70% | 60.52% | 53.89% | 55.75% |

[All scores and intervals](results/fresh_summary.csv) · [Paired sign effects](results/sign_effects.csv)

## 3. Unseen synthetic layouts

The chart columns measure mean finest-triplet intensity RMSE. Lower is better. The last column uses interior amplitude RMSE on ordinary scenes and has different units. Images below show the first held-out layout of each kind.

| Model | 24 rings | 12 random angles | 12 disks | 8 spirals | 32 other scenes |
| --- | ---: | ---: | ---: | ---: | ---: |
| F · Initial F | 0.3690 | 0.3761 | 0.3471 | 0.3270 | 0.0782 |
| O · Scenes only | 0.3695 | 0.3757 | 0.3470 | 0.3260 | 0.0767 |
| P · Fixed | 0.4001 | 0.4091 | 0.3567 | 0.3412 | 0.0767 |
| L · Fixed + Δ | 0.4610 | 0.4535 | 0.3616 | 0.3343 | 0.0793 |
| R · Rotated | 0.3976 | 0.4077 | 0.3629 | 0.3461 | 0.0777 |
| T · Rotated + Δ | 0.4908 | 0.4866 | 0.3783 | 0.3488 | 0.0816 |
| U · Disk pairs | 0.3981 | 0.4086 | 0.3643 | 0.3451 | 0.0790 |
| V · Disk pairs + Δ | 0.4847 | 0.4828 | 0.3811 | 0.3562 | 0.0820 |

![Original ring layouts](results/Rings-all.png)

![Disk layouts](results/Disk-all.png)

[Spiral](results/Spiral.png) · [Different angles](results/Angles.png) · [Rotated layout](results/Turned.png) · [Nominal](results/Nominal.png)

## 4. Erasing a stripe

A 100% response would turn black to white at the erased location. Change RMSE also penalizes changes around the stripe. Angle shuffle Δ is the change in finest-bar RMSE when azimuths are randomly reassigned without altering radii. These numbers average all 24 ring setups.

| Model | Gaps / 4 | Vertical deleted | Horizontal deleted | Change RMSE | Angle shuffle Δ | Rim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F · Initial F | 3.67 | 35.16% | 40.41% | 0.3210 | -0.0030 | 14.3% |
| O · Scenes only | 3.67 | 39.62% | 44.07% | 0.3267 | -0.0013 | 24.8% |
| P · Fixed | 3.42 | 29.80% | 19.63% | 0.3806 | -0.0058 | 31.3% |
| L · Fixed + Δ | 1.25 | 32.40% | 31.99% | 0.4436 | -0.0238 | 15.6% |
| R · Rotated | 3.42 | 26.54% | 24.05% | 0.3707 | -0.0030 | 29.2% |
| T · Rotated + Δ | 1.25 | 40.37% | 43.89% | 0.4506 | -0.0423 | 9.8% |
| U · Disk pairs | 3.75 | 31.54% | 29.05% | 0.3685 | -0.0010 | 21.4% |
| V · Disk pairs + Δ | 1.33 | 48.07% | 44.74% | 0.4397 | -0.0360 | 8.1% |

![Stripe deletion](results/Deletion.png)

## 5. Frozen transfer to July

Halo is excess edge brightness over white. Contrast measures the strength of a periodic pattern at the finest spacing. Its size alone cannot establish whether the bars are in the right place. July has no high-resolution ground truth.

| Model | Halo | Contrast | Alternate registration |
| --- | ---: | ---: | ---: |
| F · Initial F | 18.4% | 0.0592 | 0.0489 |
| O · Scenes only | 22.1% | 0.0592 | 0.0590 |
| P · Fixed | 30.7% | 0.0619 | 0.0579 |
| L · Fixed + Δ | 29.1% | 0.0788 | 0.0665 |
| R · Rotated | 31.0% | 0.0790 | 0.0645 |
| T · Rotated + Δ | 20.5% | 0.0556 | 0.0326 |
| U · Disk pairs | 22.4% | 0.0665 | 0.0760 |
| V · Disk pairs + Δ | 17.7% | 0.0853 | 0.0649 |

![July](results/July-all.png)

![Fine details](results/Details.png)

This is one matched training run per condition. The confidence intervals reflect variation across objects or camera settings conditional on those weights. Repeated rotations of the same objects are not independent replications.
