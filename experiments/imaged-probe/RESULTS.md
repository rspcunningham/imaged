# Fine detail can be decoded after pooling

The original model barely changes its output at 45° when we reassign the light directions. A new convolutional decoder can reconstruct both fine patterns from the same frozen 64-channel pooled representation. This rules out complete loss of the distinguishing information at pooling for this test. The extra information available before pooling still helps, especially when the light layout changes.

[Methods and reproduction](README.md) · [Aggregate results](results/summary.csv) · [Per-seed scores](results/individual.csv) · [Paired comparisons](results/effects.csv)

## New 45° pairs

The follow-up experiment uses continuously random training rotations. Each test pair has identical camera images. Only the assignment of light directions differs. We measured 256 fresh pairs. Every prediction is made independently. The table averages three decoder initializations, with a single shared frozen network. The two extra statistics are alternatives.

| Decoder input | Correct choice | Recovered amplitude | Difference error reduction | Full image RMSE |
| --- | ---: | ---: | ---: | ---: |
| Original Q, frozen | 50.59% | 0.33% | 0.47% | 0.0787 |
| Existing pool, each channel scaled | 93.10% | 62.15% | 79.63% | 0.0472 |
| Existing pool, whitened | 99.67% | 92.39% | 95.45% | 0.0235 |
| Pool and sum of squared light contributions | 99.80% | 93.60% | 96.45% | 0.0212 |
| Pool and direction-weighted sum | 100.00% | 98.09% | 98.07% | 0.0152 |

![First test pair at 45°](results/Patterns.png)

Error reduction uses the squared error of the difference between the two predicted images, relative to predicting no change. The amplitude column gives the component along the true change. Correct choice counts how often an individual reconstruction is closer to its own target. The white centre offset is identical within each pair.

## What changed

Whitening uses the training-set covariance to rotate and rescale the pooled features. It makes directions with little variation easier for a decoder to use. It improved the matched CNN's error reduction by 15.82 percentage points, with a paired 95% interval of 14.52 to 17.13 points. The whitened CNN scored 95.17% to 95.68% across initializations. The original model comparison also changes decoder architecture, training mix, update schedule and supervision. It cannot isolate which of those caused the original failure.

The sum of squares improved on the whitened decoder by 0.99 percentage points. An additional sum weighted by 2xy gained 2.62 points. When we kept the objects fixed and changed to a disk layout, the whitened score fell to 59.98%. Direction weighting raised that to 70.79%, a gain of 10.80 points with a paired interval of 8.44 to 13.08 points. These intervals resample test pairs, conditional on trained models.

![Transfer across angles and illumination layouts](results/Transfer.png)

## Controls

For the first continuously trained whitened decoder, the correct choice rate was 99.61%. Replacing its brightness offset by a constant left the difference score unchanged. Jointly permuting readings and positions left the scores unchanged to the precision shown. Giving both assignments the same coordinates returned accuracy to 50%, with a maximum pixel discrepancy of 0.0000026 from numerical roundoff. Zeroing the extra 2xy input in the frozen encoder dropped accuracy to 86.13%. Negating it dropped accuracy to 9.38%. The last two interventions create internally inconsistent coordinates and test sensitivity to that feature.

[Continuous-angle controls](results/continuous/controls.csv) · [Two-angle controls](results/controls.csv)

Training on 0° and 45° only also worked. On fresh 45° pairs the whitened score was 96.86%, compared with 96.78% after adding squared pooled features and 97.63% after adding the sum of squared individual light contributions. Here is the first example from the earlier evaluation set of 128 pairs. These objects are excluded from both decoder training sets.

![Original 45° example and two-angle decoders](results/Prior.png)

## Implication

The earlier drop in response amplitude after pooling was a poor proxy for how much useful information survived. The feature transformation and the decoder's training both merit testing under the ordinary scene objective. A direct follow-up would keep the original spatial architecture, examples, optimizer and loss fixed, and test whitening and direction-weighted pooling separately and together. The decisive checks are held-out illumination layouts, stripe deletion and fine-bar fidelity. These probes only learned this analytic family. They have not been evaluated as general reconstructors on the chart or July captures.
