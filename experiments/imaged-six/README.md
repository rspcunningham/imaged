# Six matched training distributions

The [results](RESULTS.md) and figures address a single question. Can changing the distribution of objects or illumination layouts improve reconstruction of fine detail with the same 1×1 model and ordinary amplitude loss?

![Examples of training scenes and layouts](results/Training.png)

|  | Perturbed rings | Random angles with original radii | Random disk |
|---|---|---|---|
| Ordinary objects | A | B | C |
| Same base objects with added fine detail | D | E | F |

## Fitting

All six fits start from the same random weights, with seed 481903. The architecture is the 104,984-parameter continuous-coordinate 1×1 network. The name refers to per-reading feature extraction before pooling. The network uses learned light-coordinate embeddings, four pooling queries, a radial normalization inherited from earlier experiments and two spatial attention layers with 5×5 sliding neighbourhoods. It predicts a residual above an enlarged central measurement. Its shortcut requires that a centre LED be present in each layout.

Each condition gets 1,024 simulated scenes and 24,576 training examples in 6,144 batches of four. There are 24 passes through all scenes. Each view stack contains 97 readings in 18×18 crops. Score the central 32×32 output amplitudes on the 4× grid with plain mean squared error. No paired objects, difference term, query decoder, test-time fitting or special high-frequency loss. Each arm uses AdamW with cosine decay from 0.0018 to 0.00012, weight decay 0.0001 and gradient-norm clipping at 0.15. The last step was fixed up front. Monitoring at steps 2048, 4096 and 6144 has no effect on training or checkpoint selection.

The six runs use common scene IDs, camera parameters, crop positions, shuffle order and update budget. Training checks SHA-256 hashes for equality of the initial parameters and target bytes within each row, and of coordinate and background bytes within each column. Saved predictions are computed with frozen checkpoints. All conclusions about training distributions use a single common initialization. Test-set uncertainty cannot estimate variation across training seeds. Earlier 10,000-step models had a different training budget, crop size and variable light counts. They are historical references only.

## Synthetic data

Original scenes 0–1023 reproduce the previous generator and hashes. They include shapes, thin lines, curves, stripe groups, textures and phase structures. The enriched generator keeps the original phase and adds 85–130 randomly placed groups of small amplitude features such as strokes, crossings, curved wires, dots and repeated stripes. Orientations are continuous. Stripe groups have 2 or 4–8 members with pitches between 8 and 24 object pixels, variable width, length and occasional curvature. No template uses three stripes. Chance arrangements and occlusion can produce three visible strokes. No chart geometry, chart image, analytic direction pair or July image is a training input. This tests a bundle of changes including density and contrast.

All three illumination conditions share a central exposure and the same simulated objective, including variable cutoff, defocus and astigmatism. Layouts use progressively less structure.

* Rings reproduce the original shifted, rotated and jittered settings for each base object, excluding ring 3. The objective cutoff ranges from 0.103 to 0.136 cycles per sensor pixel.
* Random angles redraw the other 96 azimuths independently while retaining their original radii.
* Disk uses the same new azimuths as the random-angle arm. Independently draw each radius as the maximum radius of the original layout times the square root of a uniform random variable. This samples uniformly over area. A disk draw can change the number of views that support a given frequency. That change is part of this treatment.

The noise-free simulator uses unit gains and additive backgrounds. We obtain each background from the closest original radius in that setup. This exactly preserves the original background in A, B, D and E, while avoiding an arbitrary dependence on slot order in C and F. Training caches square-root-transformed readings after subtracting the transformed offset in half precision, then adds the offset back in single precision. The network receives coordinates and transformed readings without access to the ground-truth object, pupil or background parameters.

## Tests

1. Full chart simulations use 24 unseen ring setups (12 additionally rotated), eight unseen spiral layouts, 12 random-angle and 12 random-disk layouts. The two random-layout tests reuse the first 12 ring setups' objectives and seeds. The nominal setup is separate. We display the first setup of each type and report means across each test set separately. Scores include normalized intensity RMSE at the group 9.3 triplets, whole-object amplitude RMSE, count of resolved gaps, excess peak at 12 plain edges and error at planted bright rims. As a direction diagnostic, shuffle illumination angles while preserving radii and compare bar error. The reference synthetic object is never used to fit the model.
2. In the stripe-deletion test we remove the middle dark stripe from each finest triplet in turn, hold phase fixed and regenerate the complete stack. Measure the change at the middle of that stripe as a fraction of the ideal increase from black to white. A positive number can occur with the wrong shape. We therefore also score RMSE in the full predicted change patch and count sign reversals. X denotes vertical stripes. Y denotes horizontal stripes. They occupy different chart locations.
3. For the analytical pairs, 128 previous held-out seeds 100000–100127 are each re-rendered at 0°, 22.5°, 45° and 90°. The ideal pupil and reflected assignments in this test are different from the training simulator. Within a pair the two stacks are pixel-for-pixel identical. The two directions assigned to a reading have the same radius. The renderer checks equality at every angle. Each prediction is made independently. With R the predicted A minus B and D the true A minus B, reported recovery equals Σ⟨R,D⟩ / Σ‖D‖². The separate score called skill equals 1 − Σ‖R − D‖² / Σ‖D‖². Identical outputs score zero on both. Correct choice measures how often a single result is closer to its actual target than to its partner, with half credit for ties. The four angles reuse the same underlying objects.
4. All six models see the same 97 real July green exposures after excluding ring 3 and preserving the old holdout. Rim is excess over the independent white reference at three edges. Reported contrast is the average first harmonic at the finest bar spacing across the two orientations using the existing bright-field registration. Additional registration and phase metrics are in july.csv. There is no high-resolution July truth. A strong periodic signal can be displaced or spurious. The supplementary test uses 32 previously unseen ordinary simulated objects at fresh microscope settings.
5. Paired bootstrap intervals use 5,000 resamples of whole setups or subjects. Effects denoted fine average D−A, E−B and F−C. Angles and disk average over the two object distributions relative to rings. All statistics are conditional on the realized fits.

## Files

- results/summary.csv, results/per_setup.csv and results/effects.csv give the main results and matched effects. results/axis.csv and results/stripes.csv contain stripe tests. results/rotation_summary.csv and results/pairs.csv cover ambiguity. results/ordinary.csv and results/july.csv cover other objects and real data.
- design.py defines training scenes and layouts. generate_six.py checks and simulates them. train.py fits and verifies all six arms. tests.py evaluates the models. analysis.py computes summaries. validation.py is a separate monitor. figures.py, scene.py, overview.py and viewer.py create the visual comparisons.
- The offline Compare.html viewer and the large intermediate arrays can be regenerated from the stored weights. Preview images are quantized for display. Metrics are computed on floating-point predictions.

## Replay on Linux CPU

Unzip the archive inside the experiments directory of imaged on the experimental branch at commit 0b55d50efe77dc9305859765542d88b9f54865b3. The imaged-six folder should be beside imaged-window, imaged-inverse-demo, imaged-july-factorial, imaged-july-whole and imaged-synthetic. These provide the existing simulator, scene generator, chart files and July data. Earlier direction scripts and comparison assets are bundled inside parent/. A full retraining uses about 9.5 GB of shared array storage in RAM in addition to the workers. The original host has a 16 GiB memory limit and four CPU cores available.

With a Python environment meeting ../imaged-window/requirements.txt and g++ with OpenMP, use

    cd imaged-six
    sha256sum -c SHA256SUMS
    export TP=python
    bash build.sh
    bash replay.sh

A native PyTorch fallback is available by exporting NATIVE_TORCH=1 and skipping build.sh. Use EVAL_THREADS=1 to reduce evaluation concurrency. Node 20 or newer enables the optional viewer checks. From another fresh extracted copy, use bash start.sh in place of bash replay.sh to regenerate all training data and overwrite the checkpoint and result files in that copy. CPU floating-point implementations and versions may change training trajectories. The checks in preflight.py reproduce prior reference scores. They use a historical point model unrelated to the six fresh initializations.
