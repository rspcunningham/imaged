# Mixing ordinary scenes with direction-dependent pairs

This is a matched 2 × 2 continuation experiment. See [RESULTS.md](RESULTS.md) for the findings. The standalone compare.html lets you examine each of the 128 test pairs, the bar charts, the finest triplets and plain edges. All plots use fixed display limits within each comparison. All measurements use floating-point predictions before display.

## What the networks see

Each input consists of 97 images and their 2D illumination coordinates in cycles per sensor pixel. Both networks have learned continuous coordinate features, the existing radius-dependent signal scaling, four learned queries to pool lights, two 5 × 5 sliding attention layers and a shortcut from the central image. They predict an amplitude at four times the sampling rate in each direction. No estimated lens cutoff, chart geometry, candidate frequencies or class label enter the network.

* The 1×1 network embeds each reading pointwise before pooling. It can still combine nearby locations after pooling.
* The alternating network has two extra rounds before pooling. Each light mixes nearby pixels in its image, then each pixel exchanges information between lights using their coordinates and the signal. Light streams stay separate until pooling.

The paired simulation creates two objects A and B with the same two coarse gratings and different fine gratings. In each object the fine grating can interfere with a matching coarse grating to produce the same visible beat. A symmetric set of integer illumination shifts and a circular hard pupil make that equality exact. Swapping selected light assignments leaves the entire image stack, the set of coordinates and the radius of every assigned light unchanged. Only which direction belongs to which image distinguishes the inputs. The two members run through the model independently. A model that ignores direction must predict the same image twice. This is a deliberately narrow diagnostic. The ordinary microscope simulator has a smooth pupil, jittered lights and variable aberrations.

## Training

Start from the original 10,000-update randomized-microscope checkpoints for each model, before any pair-only continuation. Use the same starting weights for both losses within each architecture. Each of the 2,048 further AdamW updates sees four ordinary 18 × 18 sensor crops and two complete pairs of the same size. Supervise the middle 24 × 24 output amplitudes. The learning rate decays from 0.00085 to 0.00008 on a cosine schedule. Weight decay is 0.0001 and the gradient norm limit is 0.15. The final checkpoint was fixed in advance. There is one run per condition.

Let e be predicted amplitude minus true amplitude, and let M be mean squared pixel value. The loss is

    [sum over eight examples of M(e) + λ × sum over two pairs of M(eA − eB)] / 8

λ is 0 or 4. Writing pair errors as their midpoint and half-difference, this multiplies the weight on the half-difference by 1 + 2λ, or 9 with λ = 4. The ordinary and midpoint terms keep the same coefficients. No partner is required at inference.

The 2,048 ordinary training objects and their randomized settings are regenerated and checked against the original hashes and setup arrays. Each contributes four crops in four shuffled passes (seed 758032). Pair seeds are 0–4095. Full batches, coordinates and labels are hashed to verify equal data and order. Every 512 updates we score 32 separate validation pairs (200000–200031). Test pairs (100000–100127) have distinct layouts. Individual spatial frequencies may recur between splits. The bar chart and July were excluded from training. All July evaluations exclude ring 3 and use the same 97 exposures and nominal positions as before, with no test-time fitting.

## Evaluation

* For each held-out pair we score the central 48 × 48 amplitude from a 24 × 24 camera crop. With D = A − B and R = predicted A − predicted B, recovered amplitude is Σ⟨R,D⟩ / Σ‖D‖². It can exceed 100%. Reduction in squared difference error is 1 − Σ‖R − D‖² / Σ‖D‖². Identical predictions score 0% on both. Choice is the fraction of individual reconstructions closer to the right target than to its partner, with half credit for ties. The best possible shared prediction is their midpoint. Its RMSE is recorded as blind_rmse.
* For the alternating model the early and late contributions to recovered amplitude are an inference diagnostic. Swap only the assignments used by the two early light blocks. If this gives difference C, project (R − C)/2 and (R + C)/2 onto D. This averages over the two possible settings of the other path. These artificial combinations cannot tell us what would happen after removing a block and retraining.
* The synthetic chart is unchanged across 24 held-out ring setups (12 have arbitrary rotation) and eight spiral layouts. The nominal setup is separate. Bar error averages intensity RMSE at the two finest triplets (group 9.3) in units of clear white. Rim is the average peak excess over white at 12 plain edges. A separate edge has a genuine 18% rim. Removing a middle stripe from each triplet in turn and regenerating the measurements should raise intensity there by 1. We also measure the effect of scrambling illumination directions at fixed radii, and rotating all coordinates 90° while holding the images fixed. Sensitivity alone does not establish accuracy.
* July rim averages three exterior peaks. The zoom illustrates the large square, while the measured edges are on the smaller square and two bar groups. July contrast measures the first harmonic at the finest expected bar spacing, averaged over orientations using the existing bright-field registration. The second registration and phase errors are in july.csv. Neither is a ground truth measurement. Raw and reconstructed images are normalized to their means in the same independent white region.
* A separate test uses 32 unseen ordinary objects under fresh randomized settings. Interior amplitude RMSE excludes a 24-pixel margin. Each bootstrap interval uses 5,000 matched resamples of complete pairs, setups or scenes. It describes sampling variation given these weights. It does not measure training-seed variation.

## Replay

Unzip the replay archive under the experiments directory of the imaged repository on the experimental branch at commit 0b55d50efe77dc9305859765542d88b9f54865b3. The resulting imaged-mixed folder should be next to imaged-window, imaged-synthetic, imaged-inverse-demo, imaged-july-whole and imaged-july-factorial. These supply the original simulator, scenes, scoring routines and July data. The archive includes the two starting checkpoints and earlier direction experiment dependencies in parent/, all four final weights, logs, CSVs, static figures and scripts. The interactive page and large intermediate image arrays regenerate on replay.

Use a Linux CPU Python environment with the requirements from ../imaged-window/requirements.txt. The run here used PyTorch on CPU. Node 20 or later enables the optional viewer checks. In a fresh extracted copy run

    cd imaged-mixed
    sha256sum -c SHA256SUMS
    export TP=python
    bash build.sh
    bash replay.sh

The optimized local kernel needs g++ and OpenMP on x86-64. For the slower PyTorch implementation set NATIVE_TORCH=1 in the environment and skip build.sh. For less concurrent evaluation set EVAL_THREADS=1. For a full retraining use bash start.sh in place of bash replay.sh in another fresh copy. It overwrites the four mixed weights and results in that copy. The training code uses Linux fork and about 1 GB of shared memory for crops, in addition to network and simulator memory. Floating point differences across hardware can change training trajectories.

Scripts train.py and preflight.py check loss scaling, gradients, matched initialization and baseline scores. bank.py regenerates ordinary scenes and launches the fits. evaluate.py checks solo inference, paired assignment swaps, order and translation consistency on selected crops and equality of local and full-field fine bar scores. analyze.py writes per-condition scores and paired changes. figures.py and viewer.py create the displays. The four file prefixes are point0, point4, alt0 and alt4. Their last digit is λ.

## Additional orientation check

overlap.py audits exact frequency tuples and sorted light layouts. After the overlap audit we added a separate check using the final weights, leaving the original test intact. rotated.py re-renders the 128 pairs analytically at 0°, 22.5°, 45° and 90° with the object and the lights rotated together. The camera pixel grid stays fixed. There is no image interpolation. The 0° arrays must exactly equal the original test arrays. At 22.5° and 45° both fine wave vectors in every pair are off the integer grid used in paired training. The analytic infinite gratings and ideal circular pupil allow this even though the rotated gratings would not be periodic on a finite 144-pixel field. The script checks that the same components pass the pupil and measures any discrepancy between the two separately rendered stacks in each pair. The network always sees identical images for the two members. The test changes both the absolute directions and sampling geometry. A loss of accuracy does not identify which component of the model failed or prove memorization. The same 128 pairs are reused, so this is a stress test rather than an independent replication.

signs.py permutes the light coordinates among all four sign choices of each fixed (|kx|, |ky|) while preserving the set of supplied lights and applying the same permutation to both members. A second probe swaps the coordinate axes globally without rotating the images. They are artificial interventions on the 0° paired test using the two difference-trained models. See signs.log and results/signs.csv.

query_probe.py puts B's measured frames in A's coordinate order, comparing like-for-like requested views. query_fig.py illustrates the actual target images for two directions chosen to show the effect on pair 001 and renders an additional ideal high-aperture target with all plane waves passed. This illustration uses knowledge of both objects. No query model was trained. deletion.py reruns the two stripe deletions in the first held-out ring setup to display before and after images, checking against all eight previously scored responses.
