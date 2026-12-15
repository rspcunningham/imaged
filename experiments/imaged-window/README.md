# Do wider tokens or sliding attention fix translation sensitivity?

This is a one-pass inverse imaging comparison. All inputs are the same 97 ordered green illumination images. Ring 3 is excluded and the other 32 held-out views stay out of inference. There is no adaptation to July or either chart, no CNN input to a transformer and no gradient descent at inference.

## Five transformers and one CNN control

| Code | Input at one token | Width | Attention per block | Parameters |
| --- | --- | ---: | --- | ---: |
| base | 2 × 2 × 97 projected to 64 | 64 | 4 × 4 windows | 113,424 |
| wide | 2 × 2 × 97 directly | 388 | 4 × 4 windows | 3,059,088 |
| slide | 2 × 2 × 97 projected to 64 | 64 | 4 × 4 sliding | 112,896 |
| both | 2 × 2 × 97 directly | 388 | 4 × 4 sliding | 3,058,560 |
| pixel | 1 × 1 × 97 directly | 97 | 7 × 7 sliding | 198,528 |

The first four models cross token width with attention layout. For the two 388 models and the 97 model the normalized measurements go straight into the residual stream. Layer normalization and learned projections inside attention still transform them. All models use two attention blocks with eight heads, learned relative position biases and a feedforward expansion of three. To divide evenly over heads, query, key and value projections use 64, 392 and 104 channels for residual widths 64, 388 and 97. The 388 comparison therefore changes input compression, internal width, parameter count and computational cost together. It cannot tell us what part of a width effect comes from the initial projection alone.

In the windowed models the second block shifts the disjoint window grid by two tokens. The sliding models give each token a local neighborhood anchored on that token. Across the two blocks their 4 × 4 neighborhoods use offsets −1 through +2 and then −2 through +1 along both axes. The pixel model instead uses a centered 7 × 7 neighborhood in each block, matching the six-pixel context on either side. The pixel comparison changes patch size, token dimension and neighborhood together. Its invariance to the input origin after undoing whole-pixel translations follows from its construction.

Each network sees square-root intensity with a small pedestal and shared per-channel standardization. Each outputs a learned correction to a fourfold nearest-neighbor enlargement of the central amplitude. The output head predicts 8 × 8 amplitude samples per 2 × 2 token, or 4 × 4 samples per pixel token. Inference uses circular padding, clips amplitude to [0,1] and squares it for intensity plots. The separate CNN control uses shared stride-one convolutions and the same central skip.

## Training

The original transformer and CNN are frozen reference checkpoints. Four new models were trained from scratch using seed 1846 and a common 2,048-scene bank. Each run samples 100,000 random crops in 10,000 AdamW updates of ten 28 × 28 camera crops each. The loss is mean squared amplitude error on the central 64 × 64 object pixels. Gradient norm clipping is 0.15, weight decay 0.0001, with a cosine learning rate schedule from 0.0018 to 0.00012. Only the final weights are used. The comparison matches training draws and updates. It does not match wall-clock time or tune the optimizer per model.

The simulator uses nominal July geometry and ring-dependent backgrounds. Eight procedural families include sharp edges, fine lines, texture and gratings. Training contains no copies of the test chart or real July captures. The 2,048 generated scene records match the original run. Training draws use the same random sequence and the code checks the per-scene counts against the baseline. Storage uses half precision for the signal above the known pedestal and for target amplitudes. Training runs in single precision.

## Evaluation

The full charts show the original unshifted output. The synthetic reference is known intensity with clear amplitude 0.55. The July reference is the dark-corrected green channel under centre illumination, displayed on the same 240 × 325 camera-pixel field. For July every method uses the same clear-glass rectangle, divided by its own unshifted mean intensity in that rectangle. The scale assumes 1.12 µm camera spacing and 2.7× magnification. Display limits are fixed within a figure. No sharpening or registration search is applied.

- Synthetic false rim averages the exterior peak on twelve plain edges relative to a clear patch. Two other squares have a genuine 18% bright rim and are scored separately. Finest bar error is the mean of two intensity RMSEs on 43 × 43 regions around the group 9.3 triplets. A gap passes if its centre is brighter than both adjacent dark bars.
- The stripe deletion test replaces only the middle stripe of one synthetic group 9.3 triplet with clear material, preserves the original phase, resimulates all 97 images and measures intensity at the stripe centre. The two orientations are tested separately at the original grid placement.
- The July rim averages three preselected exterior peaks on the small square and elements 8.1 and 8.6. July modulation is the magnitude of the first harmonic at the nominal fine bar spacing, averaged over the two group 9.3 orientations. It measures stripe strength and can increase with distortions or wrong stripe positions. The real July sample has no high-resolution truth. The main analysis uses the existing bright-field coordinates and records an alternative registration separately.
- Independent simulation scores use scenes 30000 through 30063. Their hashes are checked against the training bank. Whole-image and interior amplitude error are recorded. Interior scores exclude a 24-pixel border.

## Translation test

Shift the 97 exposures together by every combination of 0–7 whole camera pixels on each axis. Run each frozen network, then undo exactly four times that displacement in the output. Two extra 8-pixel controls realign the attention windows. For speed the shifted July calculations use a grid-aligned subfield with a margin. Several crops are checked against full-image inference. The same physical bar regions are scored in all cases.

For each object pixel compute the variance of registered intensities over the 64 origins. Average the variance over both 43 × 43 patches and take the square root. The result, rms_shift, is in units of unshifted clear white. The grid heatmaps instead show RMS differences from the original output. The 64 origins probe the same measurements, so they give no independent replicates for statistical significance. This test does not cover subpixel translations, a physically moved specimen or an image boundary.

In summary.csv, shift1, shift2 and shift4 are RMS differences between pairs of origins separated by one, two or four pixels, pooled over all origins modulo eight and both axes. The parity share is the fraction of variance explained by even and odd horizontal and vertical position. The scores marked 0 are measured at the original unshifted origin. Means are across the 64 scores, with no averaging of images before scoring.

## Reproduction

Keep the sibling directories in the archive together. The viewer is a self-contained HTML file. Open it locally to select any of the 64 shifts. The table overview.csv summarizes the measurements. The per-model CSVs contain every origin.

On Linux x86-64 with g++, OpenMP, Python and the packages in requirements.txt, run `bash replay.sh` from imaged-window. This recompiles the CPU attention routine, checks outputs and gradients against pure PyTorch, evaluates the saved weights and rebuilds all figures and the viewer. Node.js is optional for the viewer smoke test. Set TP to a separate Python interpreter with PyTorch if desired. Plotting and table scripts use python. The optimized attention routine is for contiguous float32 CPU tensors. The reference implementation in network.py works without a compiled library.

For fresh training of the four variants on a machine with at least 16 GiB of RAM, start with a fresh extraction, run `bash build.sh`, then `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train_bank.py`, then `bash replay.sh`. The code reads the baseline statistics and uses a shared in-memory bank of about 9.6 GB. A run can be resumed from a local resume.pt. The bundled weights are final states, with no optimizer files. Floating-point results depend on hardware and library versions. The archive includes the camera model source, the measurement arrays for evaluation, simulation inputs and frozen reference data. Verify extracted files with `sha256sum -c SHA256SUMS` before replay.
