# Synthetic inverse pilot

## Setup and scope

The original [synthetic chart experiment](../imaged-synthetic/protocol.md) uses ImAGeD [683f0ef](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd). The scene is a 576 × 576 grid of real amplitudes, which describe how much of the light field is transmitted. Displayed intensity is amplitude squared. The wavefront phase is known and fixed in the iterative fits and optical replays, as are the illumination, lens, gains and offsets. The central view and 96 other angles each have 144 × 144 pixels. A further 32 views only enter scoring. Ring 3 is excluded. No camera noise or model mismatch was added.

All claims here concern this numerical simulator at a fixed configuration. The target is absent from network training. Its features have informed past studies and our choice of test, so the chart is an exploratory benchmark. The eight extra images are fresh examples from the same distribution as the training scenes. Nothing here measures transfer to a real microscope.

## Two different problems

**Did the original solver reach the best possible fit?** Feed the generating image and the saved 200- and 1,000-step amplitude fits through the same simulator. Evaluate nine points on each straight line to the truth, blending field amplitudes before simulating intensity. The measured objective is the average squared difference after applying sqrt(intensity + 0.01). The negative directional derivative at the learned endpoint and strictly decreasing scores at the sampled points show room to improve. This path is available to us because we know the answer. It is a diagnostic. The actual iteration uses the prediction residual.

**Can different objects ever yield exactly the same measurements?** For this implementation the answer is yes in exact arithmetic. With fixed phase, the map from real amplitudes to the complex spectrum read by the simulator is linear over the reals. Before generating any LED image it applies fixed pixel weights, takes a padded Fourier transform and retrieves a small set of complex values. The interpolation, lens filtering and conversion into intensity depend only on those values. I counted the union of all accessed row and column pairs in the actual forward code, including any entries with zero weight. This bounds the number of independent real values that can pass through that stage.

| Views | Camera pixel readings | Distinct complex values read | At most this many real values | At least this many invisible real directions |
|---|---:|---:|---:|---:|
| 97 | 2,011,392 | 78,285 | 156,570 | 175,206 |
| 129 | 2,674,944 | 78,605 | 157,210 | 174,566 |

The last column is 331,776 unknowns minus twice the number of complex values. A change in the kernel of that linear map leaves every downstream value unchanged, even after squaring the field. There are 253,050 pixels of amplitude 0.55 and zero phase. Even restricting changes to those pixels leaves at least 95,840 independent invisible directions with all views. We can scale such a change to stay within the allowed amplitude range. This establishes nonuniqueness in this code. It does not identify the observed halo as one of those invisible changes. The rank bound depends on implementation and sampling, and is not a count of physically recoverable details.

**Practical sensitivity** is tested separately using a tapered set of stripes on a clear patch, with unit Euclidean amplitude change at every pitch. We compare the RMS change in raw intensities across all frames. The finest patterns approach the single-precision numerical floor. A small numerical response is distinct from the exact rank argument.

[Path samples](paths.csv) · [Local gradients](gradient.csv) · [Dimension count](dimension.csv) · [Sensitivity](sensitivity.csv)

## Learned estimator

I used 80 random synthetic scenes of disks, rectangles, phase changes, partially transmitting objects and a mixture of plain edges and real bright shoulders. The training simulator has exactly the same 97 input angles, ordering and brightness calibration. The model receives no true phase image. It estimates amplitude only. To evaluate its predicted camera images and run refinement we supply the true phase as in the original amplitude-only experiment.

The CNN has 115,552 trainable parameters. It takes the 97 square-root-transformed camera frames as channels, standardized per channel from training data. A 1 × 1 convolution mixes the channels, five 3 × 3 convolutions operate at camera resolution, and a final 3 × 3 convolution and pixel shuffle produce a fourfold finer residual. The skip connection upsamples the square root of the central view after removing its known background. The training loss is plain mean squared error against the true field amplitude. We used one seed, 2,000 AdamW updates, 10 patches of size 28 × 28 per update, supervision on their inner 16 × 16 camera-pixel area, and a cosine schedule. The output is restricted to [0, 1] for evaluation. This is supervised inverse regression with a fixed forward simulator. No part of this network learns the derivative of the forward model.

I used the output to initialize two existing optimizers. The original one uses sigmoid amplitude with AdamW. The other updates physical amplitude with gradient descent and clips it to [0, 1] after every step. Each is compared with its corresponding previous fit. The strongest conventional comparison used the original central measurement capped at a white reference and smoothed once. The new eight-scene comparison uses the 90th percentile of the central amplitude estimate for this cap, since those scenes have no known white region. Both initializations receive 200 steps of the same direct gradient descent in that comparison. The comparison addresses which initialization benefits the subsequent fit. It does not compare equal total costs after counting offline training.

## Scores

- Image error is amplitude RMSE against truth over the entire grid. Fine-bar error is the average of intensity RMSEs divided by true white intensity inside six boxes around the smallest bar triplets. Each box extends 1.35 bar periods from the center, rounded up. Its exact convention is defined in model.py.
- Halo height is the average of the 12 peak intensities beyond the three plain squares, divided by the estimated white intensity, minus one. The true object scores zero. Two separate squares have genuine 18% rims. A method that suppresses all bright rims could do badly on these. The table reports peaks for both separately. A peak alone does not measure correct shape or placement.
- In the paired shoulder control the network receives two independently simulated versions of the chart differing only in the real rims. The coefficient of the output difference along the true intensity difference is in control.json. This coefficient can remain high in the presence of errors common to both predictions. It is not a percentage of accuracy.
- Training and test columns in evaluation.csv are camera MSE in the transformed units defined above. All reported chart replays use the PyTorch forward model. Training updates also use the validated CPU implementation. checks.json compares both implementations.

## Reproduce

Extract [the archive](../imaged-inverse.zip) in its own folder. Work from the imaged-inverse directory. The archive contains the trained CNN, the previous chart controls, the source for the input simulator and the numerical results. The archive omits generated training scenes, which samples.py recreates. The references to prior research notes in this document refer to the original workspace.

Use Linux, bash, NumPy, pandas and Matplotlib. For the model use PyTorch CPU, NumPy, jaxtyping and tqdm. The fitting environment used Python 3.13 and PyTorch 2.9.1 CPU. If the fitting interpreter is separate from the plotting environment, set IMAGED_PYTHON to its path. Refitting requires g++ and libfftw3f.so.3.

- `bash reproduce.sh` redraws the plots and validates the supplied tables.
- `bash reproduce.sh --rerun` additionally reruns the simulator diagnostics, regenerates the synthetic scenes and rechecks the saved network and refined chart images.
- `bash reproduce.sh --retrain` also trains the network and refits both chart branches and the eight unseen scenes. It writes derived results in the extracted copy. CPU floating-point variation may change the results. The original benchmark fits are held fixed.
