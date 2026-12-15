# Scaling the standalone transformer

Four final checkpoints form a 2 × 2 experiment. The two training budgets are 10,000 and 40,000 updates. The two scene counts are 2,048 and 8,192. The first 2,048 scenes are shared. All inputs use the fixed order of 97 green exposures in imaged-inverse-demo/split.json. Ring 3 is excluded. The other 32 illuminated views stay out of all reconstructions. The independent CNN appears as a translation control.

## Design

We reused the previously trained 2,048-scene, 10,000-update weights. Three models were trained from scratch with the same seed, code, architecture and optimizer. All runs use an AdamW batch of ten random 28 × 28 camera crops, with squared amplitude error on the central 64 × 64 output pixels. Gradient norm clipping is 0.15 and weight decay is 0.0001. Each run has a cosine learning rate schedule from 0.0018 to 0.00012 over the full budget. A 40k model thus takes a different optimization path from the start. Its 10k snapshot is a diagnostic only. Every main figure uses the final weights of each condition without selecting checkpoints on chart scores.

The generator produces 256 or 1,024 scenes in each of eight procedural families with edges, irregular objects, texture, thin curves and gratings. No chart image or July measurement is used to train any model. Nominal simulation geometry matches July. Each run uses channel means and scales estimated from its own training scenes. All models retain the enlarged centre amplitude skip. Neither the CNN nor a camera simulation is part of transformer inference.

The 113,424-parameter network uses a linear projection from 388 values in each nonoverlapping 2 × 2 patch of 97 images to 64 features. Two attention blocks use 4 × 4 token windows and eight heads. The second shifts the windows by two tokens. The output head emits an 8 × 8 object patch per token. There is a fixed fourfold increase in spatial sampling on each axis.

The large training bank would exceed available memory. large.py replays the original random draws, computing their spatial union by scene in four blocks. The exact stored half-precision pixel values are kept once for every location the sampler needs. Batch order is preserved. The first block serves both large-data runs. The long run resumes its weights, optimizer moments, schedule and exact crop sequence across all four blocks. The code checks hashes and verifies cached crops against independent slices of the uncompressed tensors.

## Comparisons

The original output origin is always shown in the main charts. The synthetic chart has known intensity and a clear amplitude of 0.55. The July reference is green-demosaiced, dark-corrected centre illumination from the same 360 × 360 stack. All July panels use the same 240 × 325 sensor-pixel field and clear-glass rectangle. Each result is divided by its own clear mean. The nominal scale assumes 1.12 µm sensor spacing and 2.7× magnification. Display limits are fixed within each chart. The viewer can instead show square-root intensity. No sharpening or registration search is applied.

- The synthetic false rim is the mean exterior peak across twelve plain edges relative to a clear patch. Two other squares have a genuine 18% bright rim. Finest bar error is the mean of the two intensity RMSEs on 43 × 43 regions around the group 9.3 triplets. A gap passes if its centre is brighter than both adjacent dark bars.
- The July rim averages three preselected exterior peaks on the small square and elements 8.1 and 8.6. July modulation is the magnitude of the first harmonic at the expected bar spacing, averaged over the two group 9.3 orientations. It is a stripe strength measurement. Its value can increase with distortions. There is no high-resolution truth for July. We use the same bright-field coordinates as before, and record the alternative registration separately.
- The 64 additional synthetic scenes use indices 30000 through 30063. They are disjoint from the largest bank. Whole-image and interior amplitude error are recorded. Interior scores omit a 24-pixel border.

## Translation test

For each chart we roll the entire measurement stack by all combinations of 0–7 whole sensor pixels on the two axes, reconstruct and roll the result back by exactly four times the known shift. A further eight-pixel control on each axis restores the alignment of both attention windows. The 64 different grid positions are repeated views of a single input. They are not independent observations. The CNN checks the implementation. For speed the translated July calculations use a grid-aligned subfield with a margin. We verify several of those crops against full-image inference. The sensitivity regions are well inside both frames.

The primary measure is the RMS variation of registered intensities at the same object pixels. Divide each output by the fixed unshifted clear level for that model. Compute the variance over all 64 origins for each pixel in two 43 × 43 squares centred on the finest triplets. Average these variances, then take the square root. A value of 0.10 means that the RMS spread equals 10% of clear white. The relative measure divides that number by the spatial contrast in those regions, computed as the root mean of within-region intensity variances. It guards against declaring a low-contrast blur stable. The eight-pixel controls are excluded from all 64-origin statistics.

Shift1, shift2 and shift4 in summary.csv compare grid origins separated horizontally or vertically by 1, 2 or 4 pixels, pooled over all starting origins modulo eight and both axes. The parity share measures how much of the variation is explained by grouping the 64 origins by even or odd horizontal and vertical position. Variance within those four groups remains possible because the attention windows also move. These quantities describe the fitted architecture and do not establish causality for a specific layer.

## Width question

width.py calculates principal component spectra of normalized, mean-centred token inputs separately for each chart. This is a post-training diagnostic. The PCA directions are the best linear subspace for reproducing input variance on that particular chart. The network learns a different projection for object recovery. Small-variance directions could be important for the finest details. The variance fractions cannot be interpreted as reconstruction quality. No wider model was trained.

## Replay

Keep all sibling directories in the archive together. Use a CPU Python installation with the packages in requirements.txt. From imaged-scaling, run bash replay.sh to evaluate the saved checkpoints and regenerate the viewer and charts. Node.js is optional for the viewer smoke test. To use separate Python environments, set TP to the Python interpreter that has PyTorch. All plotting and table scripts use python. The original run used PyTorch 2.9.1 on CPU.

To retrain, use a fresh copy on Linux with at least 16 GiB of RAM and no previous optimizer state files. From imaged-scaling, start with python small.py and then bash run_large.sh. A quick cache check is available through python large.py verify. The files ending in _state.pt in a live run support resumption. The replay archive includes the model checkpoints and omits these optimizer states. Numerical and timing differences can occur on different CPUs and library versions. The original baseline is included as a frozen input.

For quick inspection use summary.csv for the final comparisons and history.csv for the 40k checkpoint series. score0 refers to the normal origin and score_mean averages the 64 grid positions. The score is intensity RMSE for synthetic and stripe strength for July. Each model directory has per-origin measurements. The scaling comparison uses one training seed and one real chart.

## Results

| Scenes | Updates | Synthetic finest bar error | Synthetic variation | July variation | July stripe strength | Whole image error, 64 other scenes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 10,000 | 0.344 | 16.5% | 16.2% | 0.127 | 0.0679 |
| 2,048 | 40,000 | 0.285 | 16.2% | 18.6% | 0.168 | 0.0672 |
| 8,192 | 10,000 | 0.350 | 17.0% | 15.8% | 0.125 | 0.0685 |
| 8,192 | 40,000 | 0.280 | 13.9% | 15.8% | 0.131 | 0.0601 |

These chart scores use all 64 origins. All four models separated all four gaps in both synthetic triplets at every position. The CNN control had mean synthetic error 0.253, July stripe strength 0.400 and zero detectable shift dependence in both cropped targets. The combined run improved whole-image amplitude RMSE on all 64 other scenes relative to the baseline. Its interior mean of 0.0485 was close to the 2,048-scene long run's 0.0486. Much of the combined run's advantage over the other long run occurred along image boundaries.

The July halo above the mean clear level averaged 8.9%, 9.5%, 8.6% and 10.0% over all shifts in table order. For the actual unshifted chart the corresponding values were 9.4%, 8.3%, 9.7% and 9.4%. The synthetic mean false rim was 16.1%, 13.8%, 15.0% and 12.2%, respectively. Single-origin effects should be treated with caution.

On July the combined model's stripe strength at the original and one-pixel-right positions rounded to the same 0.160. The recovered intensities in those two crops differed by 20.5% of white RMS. A two-pixel shift kept each 2 × 2 token intact but changed the placement within each attention window. Its difference was 13.7%. Eight pixels restored the grid and reproduced the original interior crop exactly. Scaling helped synthetic accuracy, but left strong dependence on the window origin in the July images.
