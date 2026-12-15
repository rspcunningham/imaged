# From synthetic edges to the July chart

This comparison uses the July 28 USAF target, study 8aee1270-700c-48fd-aaef-add17b1d0158. The sensor crop is 224 × 224 at top 248 and left 400. The complex field is 896 × 896. All 16 ring 3 measurements and its dark reference were removed during preprocessing. No real chart transmission mask or spatial regularizer enters any fit. No held-out observation is used to update the reconstruction.

## Comparisons

Compare the existing solver to **direct amplitude plus a smooth start** over the four existing angular splits. Examine the two individual changes separately on fold 0, the split used for the synthetic mechanism experiment. Each fold uses 97 training LEDs including the center. Its 32 test LEDs are disjoint from those of every other fold. The four folds share one chart, 128 unique held-out measurements and overlapping training sets. They provide a sensitivity check on the angular split.

- SN is the original sigmoid amplitude and nearest-neighbor initialization. Use the archived original baseline and replay fold 0 as a numerical control.
- SS keeps sigmoid and changes the starting amplitude.
- DN uses projected amplitude with the original start.
- DS combines projected amplitude and the smooth start.

All fits estimate phase, pupil, LED gains and per-LED nonnegative offsets using the July forward model and the existing full-batch AdamW with zero weight decay. Keep the phase, gain and background rates at 0.1 and pupil rate at 0.01. Use the Experiment 2 settings unchanged. The baseline logit rate is 0.1 with epsilon 1e-8. The direct amplitude rate is 0.025 with epsilon 4e-8, matching the first-order physical update at amplitude 0.5. Project amplitude to [0,1] after every direct update. For a smooth start, cap the nearest-neighbor starting amplitude at its RMS inside the original white patch and apply a Gaussian with standard deviation 5 object pixels and reflected borders. This cap and blur apply once. There is no subsequent white-patch constraint.

## Endpoints

Evaluate after 200, 500 and 1,000 updates with 1,000 as the primary endpoint. Use the original masks from the prior edge and stopping studies. For each of three fixed horizontal edges, average intensity along the strip, take its maximum 0–13 object pixels outside the edge and divide by the mean intensity of the white patch. The reported halo is the mean excess over white. Also measure the following trough at rows 12–24, white texture, the fitted gain ratio of ring 6 to the central and two inner rings, and the response of the known bar groups. Do not interpret a brighter reconstruction or increased contrast alone as improved resolution.

For each held-out LED, apply the original gain and offset calibration and score the square-root intensity residual on disjoint pixels. Score the fine bars and edge regions separately, using calibration outside each region and its guard. Include all held-out LEDs for the global and edge comparisons. Separately track all 108 outer-ring views over the six group 9 rectangles. Report paired changes including medians and counts because a few captures can dominate a pooled mean. The images do not supply an independent high-resolution ground truth.

This design was recorded while the earliest updates of fold 0 were running. It is an exploratory transfer test of a hypothesis developed on this acquisition.
