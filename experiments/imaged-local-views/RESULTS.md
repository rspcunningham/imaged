# What changes when a model sees neighbouring pixels before pooling lights?

The local model uses the extra pixels. It improves edge brightness and whole-chart error. The pointwise control preserves the finest stripe more faithfully. Both gain little from precise direction labels in these tests.

[Protocol and replay instructions](METHODS.md) · [Training](out/Training.png) · [Learned filters](out/Filters.png) · [Matched comparisons](out/Paired.png)

## Controlled comparison

Four learned filters operate independently on every capture. The 1×1 control applies four nonlinear functions to a single reading. The 3×3 version adds 32 trainable weights on surrounding pixels. Both then combine the features with illumination coordinates, pool over lights and apply the same spatial transformer architecture. The networks started at equal predictions to numerical precision, saw identical batches and finished 10,000 updates. Over the last 1,000 updates, training amplitude RMSE was 0.06704 and 0.06696 respectively.

| Frozen model | Rings, finest RMSE | Rings, rim | Spirals, finest RMSE | Spirals, rim | July, rim | July, finest contrast |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 0.294 | 14.1% | 0.466 | 62.7% | 28.6% | 0.400 |
| Sliding pixel transformer | 0.335 | 12.1% | 0.501 | 46.6% | 17.9% | 0.090 |
| Previous attention | 0.367 | 11.1% | 0.386 | 17.5% | 17.9% | 0.060 |
| 1×1 control | 0.339 | 7.9% | 0.346 | 19.6% | 16.5% | 0.065 |
| 3×3 per capture | 0.339 | 6.9% | 0.365 | 16.6% | 16.1% | 0.068 |

The figures show the first draw in each group. The table averages 24 ring and eight spiral setups on the same chart. Fine error is group 9.3 intensity RMSE. Lower is better. Rim is signed excess brightness at plain edges. July is one real field and uses a separate edge protocol. All inference used frozen weights with 97 exposures, excluding ring 3. Withheld July exposures stayed out of inference. The CNN and sliding pixel transformer used one geometry and a larger training budget. Only the last two rows isolate local context.

- Moving from the old attention model to 1×1 features reduces fine error by 0.028 on rings and 0.040 on spirals. Adding the neighbourhood changes it by −0.00032 on rings (paired 95% interval −0.00449 to +0.00389) and +0.01923 on spirals (+0.01642 to +0.02220). The 1×1 control wins on all eight spirals.
- The 3×3 model lowers whole-chart amplitude RMSE from 0.06987 to 0.06436 on rings and 0.06176 to 0.05224 on spirals. It reduces absolute error on genuinely bright 18% rims from 6.11 to 4.46 percentage points on rings. The absolute plain-edge error also falls from 7.94 to 7.01 points.
- The 32 other held-out scenes have interior amplitude RMSE of 0.06414 with 1×1 and 0.06392 with 3×3. The CNN leads at 0.05734. Intervals in [paired.csv](out/paired.csv) describe setup variation on one chart and one training seed. They omit uncertainty across training runs.
- On July, adding the neighbourhood increases vertical-bar contrast from 0.047 to 0.077 and reduces horizontal-bar contrast from 0.083 to 0.058. Neither model cleanly separates both finest triplets. The CNN has stronger, distorted stripes. The real chart lacks an exact high-resolution target.

## Does the model respond to an actual change in the specimen?

We removed the centre black stripe of each finest triplet in turn, held phase fixed and resimulated all measurements. Both new models passed the simple four-gap test on all 32 original setups. The stripe change distinguishes them.

| Model | Rings, present → removed | Spirals, present → removed |
|---|---:|---:|
| Truth | 0% → 100% | 0% → 100% |
| CNN | 0.2% → 100.9% | 13.0% → 146.6% |
| Sliding pixel transformer | 21.1% → 96.8% | 46.7% → 138.6% |
| Previous attention | 44.4% → 87.3% | 37.9% → 95.7% |
| 1×1 control | 22.6% → 86.0% | 20.2% → 90.0% |
| 3×3 per capture | 28.2% → 84.0% | 23.8% → 85.3% |

These values are mean reconstructed intensity at the deleted stripe, as a percentage of clear white. The 1×1 model has a more accurate response to deletion on 23 of 24 ring setups and six of eight spirals. A lower whole-chart error can hide damped fine detail. [Stripe pairs](out/Deletion.png) · [All measurements](out/deletion.csv)

## Which input matters?

| Intervention on 3×3 | Rings, finest error | Spirals, finest error |
|---|---:|---:|
| Original measurements and coordinates | 0.3389 | 0.3649 |
| Shuffle directions at fixed radius | 0.3404 | 0.3682 |
| Rotate directions 90° | 0.3394 | 0.3655 |
| Replace coordinates with original ring positions | 0.3513 | 0.5079 |
| Feed a flat patch to each first-layer filter | 0.4017 | 0.3959 |

At inference, replacing each neighbour with the centre reading preserves the response to uniform brightness. This hurts the 3×3 model on every chart setup, even with later spatial attention intact. It measures reliance on those features after training. The 1×1 control measures the value of having them available during training.

Correct directions beat shuffled directions on 19/24 ring setups and 8/8 spirals for the 3×3 model. The magnitude is small. On 32 other objects, average interior amplitude error goes from 0.063922 to 0.063987 with shuffling, 0.063954 with a 90° rotation and 0.063898 with reversal. Predictions do change. Precise absolute directions add little measured accuracy. The nominal substitution changes radius and direction together, including the fixed radial normalization. This experiment cannot establish that the models learn an instrument from scratch.

[Direction tests](out/Directions.png) · [Examples](out/Altered.png) · [Other objects](out/other_direction_mean.csv) · [Subset tests](out/sensitivity.csv)

## Full charts and data

[July](out/July.png) · [Rings](out/Synthetic.png) · [Rotated](out/Rotated.png) · [Spiral](out/Spiral.png) · [Nominal](out/Nominal.png) · [Details](out/Details.png)

[Summary](out/summary.csv) · [Per setup](out/charts.csv) · [July orientations](out/july.csv) · [Other scenes](out/other_mean.csv) · [Order and translation checks](out/invariance.csv)

The separate offline viewer is regenerated by replay.sh. It contains all 34 examples with synchronized zoom. The three archived models reproduce prior numerical scores. Joint permutation of captures and coordinates changed predicted amplitude by at most 0.0000033 on the test crops. Rolling by one row and two columns and undoing the corresponding output shift gave zero difference in these tests.
