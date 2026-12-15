# Decoding fine patterns across the illumination pooling step

[Results and interpretation](RESULTS.md) · [Frozen model instrumentation](extract.py) · [Readouts](probes.py) · [Interventions](controls.py) · [Statistics](summary.py)

## Test

Q from the preceding quadratic coordinate experiment is frozen. Q is the continuous-coordinate 1×1 model with the two extra orientation features, trained on ordinary scenes mixed with symmetric rotated pairs using reconstruction and difference losses. The checkpoint SHA-256 is ddb56e877a330b2ea96ca00129fdd58ba2ad826676b16757480f65480a9727fe. We verified that hash before and after the runs.

Each paired scene has two different possible objects. They share the same camera images, light radii and full set of light positions. Between A and B only the assignment of directions to images changes. At 45° even the two absolute coordinate components match, so the signs matter. These statements apply to the symmetric test. A separate disk transfer test keeps the objects, camera radii within each pair and identical A/B frames, but the two sets of light positions can differ.

All predictions are made from a single assignment. No decoder sees both inputs or candidate answers together. Batch members are independent throughout the forward pass. Pairs enter only the supervised training objective and the evaluation. Full targets are analytic, with no chart or real measurements. The shared centre exposure supplies the same constant offset for both assignments, just as in Q. The independent constant-offset control removes that input.

## Frozen features and comparisons

Let C_j be a light's 64 weighted channel contributions immediately before they are summed, including the original normalization by the square root of 97. Let Z be the exact tensor delivered to the first spatial block. Z is the sum of C_j plus the original coverage and central-light terms. The extraction checks this identity and verifies the per-light statistics against explicit products. The maximum observed discrepancy in Z was below 0.000001. All 97 images and coordinates have the same assignment throughout the upstream network.

| Key | Information available to the decoder |
| --- | --- |
| frozen | Q's original spatial attention and output layers |
| standard | Z with each channel centred and rescaled to unit standard deviation |
| white | Z with the same rescaling followed by a fixed whitening transform |
| square | Whitened Z and a whitened copy of the channel squares of standardized Z. Available after pooling. Two-angle control only |
| second | Whitened Z and the additional whitened sum of C_j squared channel by channel, computed before the sum over lights |
| cross | Whitened Z and a whitened second sum of C_j weighted by 2xy using the existing x = 4 kx and y = 4 ky of each light |

The last two conditions probe extra statistics available before pooling. They do not fit an unrestricted network on all 97 individual tokens. The direction-weighted condition explicitly reuses the known coordinates. All transforms are fixed from the decoder training partition only, using every third location along each spatial axis. Whitening multiplies by the inverse square root of the correlation matrix, with eigenvalues floored at 0.000001. The measured minima exceeded this floor. This invertible linear operation mixes channels and amplifies directions with small variance. It adds no new measurements.

## Matched protocol

All new decoder networks have 41,648 parameters. The 64-channel inputs are zero-padded to the same 128 dimensions as the extra-statistic controls, leaving the corresponding first-layer weights inactive. A 32-channel linear lift, four valid 3×3 spatial convolutions with SiLU and residuals, and a 16-channel output with 4× pixel shuffle predict image amplitudes. Each sensor site has a 9×9 receptive field, as in Q. The output is scaled by 0.2 and added to the common centre offset. The objective is the mean image MSE plus the mean MSE between predicted and true pair differences. Each model uses 2,048 AdamW updates, 8 pairs per update, cosine learning rate decay from 0.002 to 0.0001, weight decay 0.0001, gradient clipping at 0.3, and the final checkpoint. Each epoch shuffles whole pairs. Three initializations and schedules are matched across conditions. Inputs have 18×18 sensor pixels during training and 24×24 during evaluation, giving 24×24 and 48×48 object pixels respectively.

* The first experiment uses 4,096 new symmetric pairs, half at 0° and half at 45°. The follow-up repeats the same base scenes at independent continuous angles uniform over a full circle. Each trained decoder sees 4,096 pairs on four passes. The original Q remains frozen throughout.
* The fresh set has 256 unseen pairs at 0° and 45°. The first 128 also appear at 22.5°, 40° and 50°. Disk illumination at 45° tests the same 256 objects with a changed acquisition layout. The disk generator samples positions subject to visibility conditions. An additional 128 earlier pairs at 45° are reported separately. Test scenes are reused across angles and layouts and kept out of decoder training.
* For true difference D and predicted difference R, recovery is the summed inner product of D and R divided by summed squared D. Error reduction, called skill in the tables, is one minus summed squared error in R divided by summed squared D. Positive changes and correct choices are distinct. The former checks if the two predictions move in the right direction. The latter assigns each individual prediction to whichever true image is closer by squared error. Ties earn half credit. Candidates are used only to score the predictions. RMSE uses the full amplitude image.
* Reported scores pool squared errors over images and initializations, giving equal weight to each run. We resample whole objects 5,000 times for paired bootstrap intervals, grouping all decoder seeds per object. These intervals condition on the fitted networks. Seed-specific scores are also included. Individual sign interventions use the first seed.

## Reproduce on Linux

The experiment extends the two previous archives, Imaged-rotated-pairs.zip and Imaged-quadratic.zip. Extract those and this archive into the experiments directory of the imaged experimental branch at commit 0b55d50efe77dc9305859765542d88b9f54865b3. Keep imaged-probe, imaged-quad and imaged-turn side by side. Use Python with the dependencies in imaged-window/requirements.txt, g++ with OpenMP, Linux multiprocessing with fork, and at least 16 GiB of RAM with 3 GiB of shared memory. The run here used CPU PyTorch 2.9.1. With the supplied checkpoints the earlier training runs do not need to be repeated.

    cd imaged-turn
    bash build.sh
    cd ../imaged-probe
    sha256sum -c SHA256SUMS
    bash replay.sh

Use a fresh extraction. Replay writes new outputs to results and results/continuous. It regenerates per-object compressed tables and example arrays. The compact archive includes the first-seed decoder weights and fitted transforms for each condition, training curves, summary tables, controls and figures. Exact floating-point results can vary with platform. The controls replay tests an intact prediction, a fixed centre offset, joint permutation, repeated assignments, and suppression or sign reversal of the additional product feature.
