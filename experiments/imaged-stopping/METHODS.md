# Methods and reproduction

## What was fit

The [ImAGeD code at 683f0ef](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd) reconstructs one crop from the [July 28 USAF chart](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9). The source essay is [Imaging is Learning](https://www.rspcunningham.com/imaging-is-learning). The [protocol](protocol.md) records the planned predictions and the analyses added along the way. There was no external preregistration. The chart had already been used for model and data checks.

We validated the original manifest and removed the 16 ring 3 captures and `darkG-03.npy` **before** dark subtraction, normalization, initialization, or optimization. We kept the same physical ring numbers. We demosaiced the green channel on sensor rows 248–471 and columns 400–623 inclusive. For each exposure we subtracted its remaining mean dark image and divided by exposure duration. The same six dark frames underlie both sets. This can correlate errors. No illuminated image contributes to dark subtraction.

Each of four fits includes the central LED plus three of every four LED positions per ring. [The splits](splits.json) hold out the positions whose index modulo four equals the fold number.

| Ring | Captures | Fit | Withheld | A | B |
|---|---:|---:|---:|---:|---:|
| Center | 1 | 1 | 0 | 0 | 0 |
| 1 | 8 | 6 | 2 | 1 | 1 |
| 2 | 12 | 9 | 3 | 1 | 2 |
| 4 | 24 | 18 | 6 | 3 | 3 |
| 5 | 36 | 27 | 9 | 5 | 4 |
| 6 | 48 | 36 | 12 | 6 | 6 |
| **Total** | **129** | **97** | **32** | **16** | **16** |

On a nominal circular pupil and a 3,201 × 3,201 grid, the [union of training apertures](tables/coverage.csv) covers about 99.55% of the area covered by all retained apertures. This geometric fraction says nothing about the strength of the signal at any frequency.

The training divisor is the maximum corrected intensity over the 97 training images in that fold. We initialized the object from the central image. Full-batch AdamW optimized the 896 × 896 complex field, pupil (phase radial order 3, amplitude order 0), and individual nonnegative gains and backgrounds. Learning rates are 0.1 for the object, gains and backgrounds, 0.01 for the pupil, all constant, zero weight decay. There are 1,000 updates from scratch per fold. Step 0 is the initial state. All objective values refer to completed updates, including step 1,000. Evaluation is more frequent early in the fit, then every 25 steps from step 100. See [the 53 checkpoints](tables/fold0.json). No validation score enters a gradient update.

## What is scored

Given unit-gain, zero-background predicted intensity *p* and signed corrected measurement *y*, each pixel contributes

```text
(sqrt(g p + b + 0.01) − sqrt(max(y + 0.01, 0)))²
```

The optimizer averages this over all 97 × 224 × 224 training pixels with its current fitted parameters. For the comparable **prediction** scores, put all observations in units of the central capture maximum (2,800,000). The gain absorbs the output scale, and for fixed training parameters both gain and offset are converted to the common scale. The 0.01 inside the square root makes rescaling a finished loss inappropriate. Only the 96 noncentral training LEDs and 32 withheld LEDs enter these comparisons.

The object and pupil are frozen. Divide each view into 8 × 8 tiles of 28 × 28 pixels. Trim three pixels on each edge of every tile. For each of four tile parity classes, fit a nonnegative gain and constant offset on the 7,744 pixels of that class, then score the other 23,232 pixels. The optimizer uses analytic gradients and checks constrained stationarity. No query pixel enters the calibration used to predict it. Each unguarded pixel serves as a query three times across rotations. Average the four MSEs, then average the LED scores. The training views participated in object and pupil fitting, including all their query pixels. Withheld views supply only calibration pixels at evaluation time. The two sets are comparable under a common scoring rule but are not equally unseen. The primary score is a conditional prediction task.

All exported loss tables are in raw units. Where indicated, plots multiply by 1,000. A pooled percentage compares two means. A median percentage summarizes the individual ratios. The paired in-training score of a given LED averages the three fits that included it. All retained LEDs enter the main comparisons.

### Selection and sensitivity

- The two 16-LED halves alternate positions within each ring, reversing assignment in ring 2. Minimize mean loss across the saved checkpoints on A and score that step on B. Repeat with A and B exchanged. Pool one test score per LED. This evaluates a retrospective choice. It uses a full optimization trajectory and measures no computation savings.
- The minimum on all held-out data is descriptive. Selecting it and reporting its performance on the same data would favor the method. The [selection table](tables/selection.csv) also reports the best saved training objective and a sampled moving-variance adaptation of [Wang et al.](https://arxiv.org/abs/2112.06074). It uses the five latest intensity arrays on a 25-step grid, keeps the end of the lowest-variance window and waits 100 steps for improvement. If patience never expires, the recorded step is the best available at the budget limit.
- In each of 2,048 replays, repartition the same 32 LEDs independently per fold, preserving the A/B counts in the table. Score both directions and pool across folds. These are correlated partitions of one chart. Their spread measures dependence on the validation assignment. It is not a confidence interval over scenes. Seeds are in [split_check.py](split_check.py).
- For the two alternatives without new-view calibration, use the componentwise training-ring median of gains and offsets, or their mean at the two adjacent positions. Score each of the same 30,976 unguarded pixels once. [The transfer table](tables/transfer.csv) applies each choice of step to each scoring rule on disjoint LEDs. Percent changes are relative to a fixed step under the **same scoring rule**.
- A separate direct image predictor takes the pixelwise average of the two surrounding corrected training intensities and clips negative values to zero. It uses the same per-view calibration masks as the reconstruction. The two source LEDs are confirmed in training and adjacent by physical azimuth. The wider pairs and ring average keep the reconstruction unchanged. The uncalibrated pair uses the clipped mean as is. The flat control predicts the constant mean support amplitude, bounded below by 0.1. Relative loss divides by flat loss separately for each LED.

### Chart diagnostics

[The existing template](mtf_template.json) fixes the comparison regions. In the object, white variation is the standard deviation divided by the mean in the white rectangle. For each bar rectangle, normalize intensity by the white mean, trim the outer fifth on both ends parallel to the bars, average along the bars, then regress on a constant and sine and cosine at the nominal chart frequency. The reported response is the Euclidean norm of the two sinusoid coefficients, first taking the median across rectangles within each group per fold, then averaging folds. Stronger modulation can include artifacts. Neither this quantity nor white variation is a calibrated measurement of accuracy.

Local **prediction** scores use sensor coordinates. Fit one gain and offset on 19,816 pixels outside all 19 query rectangles and a 12-pixel margin from rectangles and image boundaries. Compute a mean per rectangle, then weight the 12 group 8 and six group 9 rectangles equally within their groups. The white rectangle is its own region. A direct image predictor gets identical treatment. Local and tiled losses have different support and query masks.

## Reproduction

Two CPU environments were used. Training, snapshots and simulation checks ran with Python 3.13.5, torch 2.9.1+cpu, NumPy 2.5.5, jaxtyping 0.3.11 and tqdm 4.70.1. Scoring and plots ran with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8 and Pillow 13.0.0. Small numerical differences are possible with different libraries or thread counts.

Run commands from the extracted report directory. To audit the delivered tables and rebuild statistical figures without raw inputs, use the analysis environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python geometry.py
python designs.py
python analyze.py
python split_check.py
python transfer.py
python distance.py
python bracket.py
python layout.py
python influence.py
python audit.py
python figures.py
```

To refit, use a new empty results directory and a separate copy of the report. The original, complete study folder is required for manifest validation. The scripts apply the exclusion after that check. Point `FIT_PYTHON` to the training environment and `PYTHONPATH` to the pinned checkout.

```sh
export FIT_PYTHON=/path/to/torch/environment/bin/python
export PYTHONPATH=/path/to/imaged/src
study=/path/to/20260728-122052-usaf-g9
results=/path/to/new/results
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$FIT_PYTHON" run.py "$study" --out "$results"
```

Alternatively, extract the separate model ZIP into `$results`. The top level must contain `fold0` through `fold3`. Each includes training-normalized observations, illumination frequencies, the step log, metadata and 53 complex object and pupil snapshots with training gains and backgrounds. Recreate the predicted intensities directly, skipping optimization.

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$FIT_PYTHON" snapshots.py "$results"
```

Starting from either source, use the following commands. Use a fresh cache directory for each run. Saving projections needs about 5.5 GB of additional disk. The packaged viewer and static plots already contain the object previews.

```sh
python evaluate.py "$results"
python analyze.py --results "$results"
python baselines.py "$results"
python local.py "$results"
python split_check.py
python transfer.py
python distance.py --results "$results"
python bracket.py --results "$results"
python layout.py
python influence.py
python figures.py
python images.py --results "$results" --cache "$results/previews"
```

The optional independent simulator check requires the original study and reconstructs six images at five steps per fold with the double-precision full-grid implementation. When the previous no-ring-3 study is available, supply its `results` directory via `--previous` to compare all 128 old predictions as well. The table audit separately compares all 512 matched scores at 200 to [the earlier results](tables/reference200.csv), checks the fold and split assignments, and can recompute all withheld query losses from the stored gains and offsets. Retain the delivered simulation tables if the raw study is unavailable.

```sh
"$FIT_PYTHON" verify.py "$study" --results "$results"
python audit.py --results "$results"
```

The original input data are separate from this report. The included `info.json` lists only retained data for geometry checks. Fitted state files contain the complex arrays and calibration parameters needed for inference, without optimizer states. The offline viewer uses 2 × 2 intensity averages for display, rescaled to the white mean and clipped to [0, 1.4]. All quantitative object diagnostics use the original 896 × 896 arrays.

### Proposed splits

The [short blocks](tables/proposal_short_blocks.json) withhold two consecutive angles at a time on rings 1, 4 and 6, and three on rings 2 and 5. Assign successive blocks cyclically to folds 0 to 3. The [quadrants](tables/proposal_quadrants.json) hold out a quarter of each ring by azimuth. Both retain the central initialization. The [angular interpolation scores](tables/bracketing.csv) identify the closest retained angle on each side within that design. For left and right distances *l* and *r*, the left weight is *r/(l+r)* and the right weight is *l/(l+r)*. Use the same clipping, calibration and masks as the original image baseline. Fold 0 of the original data cache supplies all observed images converted into the common units. No reconstructed array or fitted calibration enters this interpolation. These are exploratory results for image averaging alone.
