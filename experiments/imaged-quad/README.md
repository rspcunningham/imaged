# Do explicit orientation features recover the missing diagonal?

[Findings and figures](RESULTS.md) · [Architecture](quadratic.py) · [Training](fit_quad.py) · [Direction tests](quadstats.py) · [Feature interventions](intervene.py)

## Model and comparisons

All four new models start from the previous F checkpoint, a continuous-coordinate 1×1 network trained on simulated disk illuminations and objects enriched with fine features. Its camera input contains 97 images with signed coordinates, with ring 3 excluded for the measured data. Its first coordinate layer originally received x, y, radius, and sine and cosine features. Here x = 4 kx and y = 4 ky, the existing dimensionless coordinates. A zero-initialized linear map projects two additional values to 64 channels. The model adds that projection before the first SiLU. This is equivalent to extending the first weight matrix by two columns. It adds 128 trainable parameters, giving 105,112 in total. The baseline network has 104,984. The signed terms are x² − y² and 2xy. These are r² cos(2θ) and r² sin(2θ). Changing one coordinate sign reverses only the second term. Reversing both light axes together leaves the two terms unchanged.

| Model | Coordinates added | Layout of paired examples | Loss | Comparison |
| --- | --- | --- | --- | --- |
| F | None | No paired training | Image only | Common starting point |
| T | None | Rotated symmetric | Image and difference | Previous control |
| Q | Both signed terms | Rotated symmetric | Image and difference | Q versus T |
| V | None | Rotated disk | Image and difference | Previous control |
| D | Both signed terms | Rotated disk | Image and difference | D versus V |
| A | x² − y² and the absolute value of 2xy | Rotated disk | Image and difference | D versus A isolates sign with equal capacity |
| U | None | Rotated disk | Image only | Previous control |
| N | Both signed terms | Rotated disk | Image only | N versus U and D versus N |

The original coordinates remain signed in every model. “Unsigned” in the figures describes only the extra product. Previous controls use existing weights and measurements. The new fits reproduce the starting predictions, first loss and hashes of all training data, coordinates, targets and ordering from the corresponding controls.

## Protocol

Each continuation uses 2,048 AdamW updates, four ordinary examples and two complete pairs per update. The 1,024 ordinary objects are newly generated with respect to F. These are the same 1,024 scenes as the previous continuation study. The 4,096 pairs use continuously random orientations. Each pair has two different targets and exactly the same camera pixels. Only the assigned light directions differ. Symmetric pairs preserve the entire set of coordinates. Disk pairs use random positions conditioned on visibility, with affected positions reflected in the second member. They preserve per-reading radii and can change the coordinate set.

Each fit minimizes the sum of eight image amplitude MSEs plus four times the sum of two pair-difference MSEs, divided by eight. N omits the difference term. Cosine decay goes from 0.00085 to 0.00008 with weight decay 0.0001 and gradient clipping at 0.15. Each target is the centre 24×24 object pixels from 18×18 sensor crops. Validation on a separate 24 pairs does not affect checkpoint selection. There is one seed per condition. Reported intervals use 5,000 paired bootstrap resamples of objects or layouts, conditional on the fitted models.

## What the scores mean

* The primary test renders 128 unseen symmetric pairs at 0°, 22.5°, 45° and 90°. The angle sweep adds 13 rotations for the models trained with difference loss. The 17 angles reuse the same pairs. At 45° all 2,136 coordinate changes preserve the two separate absolute components while changing one sign.
* Let d be the true A minus B image and r the predicted A minus B image. Projected recovery is the sum of inner products of r and d divided by the summed squared norm of d. The correct amplitude scores 100%, even if other output errors remain. Reduction in difference error uses one minus the sum of squared errors in r divided by the same denominator. It penalizes unrelated changes. Identical predictions score zero on both measures. Individual accuracy scores the fraction of outputs closer to their own target than to the other target.
* A further 128 pairs use fresh camera settings and continuous rotations under both symmetric and disk layouts. Randomizing coordinate signs for each light, identically for the two members of a pair, preserves magnitudes. Sign advantage is the projection with the true settings minus the projection with the randomized signs.
* Inference interventions on Q and D selectively zero the new axis term, zero the new product or negate the product. Existing coordinate features, measurements and weights stay unchanged. These interventions can move inputs outside the training distribution.
* The internal diagnostic measures the RMS difference between paired activations at 45° relative to 0° on the same 128 pairs. The coordinate encoder is measured over reassigned lights only. Spatial layers use the central 12×12 sensor cells and output uses the corresponding 48×48 target. This measures the magnitude of a response. It does not establish how much information could be decoded or identify the cause of any attenuation.
* As before, the full chart tests use 24 ring, 12 random-angle, 12 disk and 8 spiral settings. Finest-bar RMSE is intensity error on the two finest triplets in units of clear white. Stripe deletion renders all views again after erasing the centre stripe. We score brightening at its former location and error over the entire change patch. July uses frozen weights and no calibration against the test target. Its halo measures excess brightness on three edges. The fine contrast score can increase even when bars are misplaced. July has no high-resolution reference.
* All measurement scores use full-precision outputs. Figures use common display limits. Full-field previews quantize amplitude to eight bits after half-precision storage, and average 2×2 output pixels for the July overview. Zoomed July detail uses the original amplitude crop.

## Reproduce on Linux

The archive is an add-on to the rotated-pairs study. Extract both imaged-quad and imaged-turn as siblings under experiments in the imaged experimental branch at commit 0b55d50efe77dc9305859765542d88b9f54865b3. The older archive supplies the simulator support code, baseline predictions and weights. The experimental checkout supplies imaged-window, imaged-inverse-demo, imaged-july-whole, imaged-july-factorial and imaged-synthetic.

With Python packages from imaged-window/requirements.txt and g++ with OpenMP, start in the experiments directory.

    export TP=python
    cd imaged-turn
    bash build.sh
    bash replay.sh
    cd ../imaged-quad
    sha256sum -c SHA256SUMS
    bash replay.sh

The earlier replay rebuilds large arrays used for showing the baseline pictures. The new archive contains the measured scores and figures for inspection without replaying. For training from F, run bash start.sh in a fresh imaged-quad extraction in place of its replay step. This uses Linux fork, shared memory and four CPU workers. Both replays overwrite results within their own folders. A native fallback is available with NATIVE_TORCH=1 and no build step. Hardware and floating point differences can change training trajectories.

For the post hoc [response analysis](response.py), a positive pair has a lower total squared error under the correct assignment of the two outputs than under the swapped assignment. The best-scale calculation uses the test references for diagnosis only. This analysis is separate from the main individual accuracy score. The same July field and synthetic chart were used in earlier work, so visual comparisons are exploratory. Replay performs strict integrity checks. On different hardware a fresh training run can fail the exact comparison with archived weights even when the outputs are similar.
