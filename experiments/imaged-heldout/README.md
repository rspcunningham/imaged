# ImAGeD held-out illumination experiment

**Question.** When reconstruction learns one background per LED, a shared background for each radius, or no background, how well do the recovered object and pupil predict spatial structure in new views after calibration?

This is a real-data pilot on one crop of one resolution target. The primary comparison gives every candidate the same per-view calibration budget on each unseen view. A sensitivity check allows gain only. The acquisition has no registered high-resolution ground truth for this crop. A model that predicts the withheld images more accurately could still recover the specimen less accurately.

## Data and split

- [ImAGeD code](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd) at commit `683f0ef2e269ab252b74e49aa83eedc7a52e2dfd`.
- [July 2026 USAF group-9 target](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9) at dataset revision `0621cefa83db81b4cca588f1a2050c17e14d9926`.
- A 224 × 224 sensor crop, rows 248 to 471 and columns 400 to 623 inclusive. This matches the earlier small pilot. The solver estimates an 896 × 896 complex object.
- The four folds in `splits.json` keep the central LED in every fit. Within each noncentral ring, hold out every fourth LED and rotate the starting index over four folds. Each fit sees 109 LEDs. The other 36 views are held out from reconstruction. Every noncentral view appears once as a withheld view.
- Green demosaicing, mean dark subtraction by exposure and exposure correction match the repository defaults. Each fold uses the maximum corrected training intensity as the divisor for both training and held-out pixels. Signed observations are preserved. The seven dark calibration frames are shared between training and held-out measurements. A common dark frame can give rise to correlated noise.

## Reconstructions

All candidates fit the same object representation, pupil and per-LED gains. Each starts from the central capture and uses 200 full-batch AdamW steps, no weight decay, a 4× linear grid ratio, pupil phase order 3 and amplitude order 0. Learning rates are 0.1 for the object, gains and learned backgrounds and 0.01 for the pupil. The training loss is mean squared amplitude error with an intensity floor of 0.01 inside both square roots. The saved final training loss is measured just before the last optimizer step, as in the repository. Held-out prediction uses the final updated parameters.

| Mode | Background during fitting |
|---|---|
| `zero` | Always exactly zero |
| `ring` | Seven learned nonnegative values, one for the center and one for each ring |
| `learned` | 109 learned nonnegative values, one per training LED |

For the per-LED initialization the repository uses the larger of the approximate first intensity percentile and 30% of the mean, floored at 1e-8. A ring starts at the mean of its members' initial values. The optional `frozen` mode fixes the per-LED initial values and is outside the primary three-way comparison.

## Prediction and scoring

1. Freeze the reconstructed object and pupil. Use the repository's differentiable forward operator at the 36 held-out angles to predict intensity with unit gain and no offset. The object and pupil are never updated using these views.
2. Divide each image into 8 × 8 tiles of 28 × 28 pixels. Keep only the center 22 × 22 pixels of each tile. The discarded three-pixel border per tile separates support and query by six unused pixels. This avoids direct sharing of demosaicing neighbors.
3. Divide the tiles into four classes by row and column parity. In each of four rotations, calibrate on one class of 7,744 pixels and score on the other three classes of 23,232 pixels. All methods use identical masks. A pixel may serve as support in one rotation and query in other rotations. Each rotation starts a new calibration. The four losses are averaged per view.
4. For support pixels, let `p` be the predicted unit-gain intensity and `y` the signed measurement. Fit a nonnegative gain `g` and nonnegative offset `b` by minimizing the mean of the following loss. The `gain` sensitivity check fixes `b = 0`. Both use a bounded two- or one-variable convex fit, with the projected gradient checked for convergence.

   ```text
   (sqrt(g p + b + 0.01) - sqrt(max(y + 0.01, 0)))²
   ```

5. Measure this loss on query pixels. The main score is `amplitude_mse` with `calibration=affine` and `group=equal_led`. This compares the spatial structure of held-out views conditional on a small calibration sample from each view. Absolute brightness and background are supplied by that calibration. A gain-only rule places a larger burden on the object to reproduce additive light and can change model rankings.

## Reading the outputs

- `results/summary.csv` contains means by fold and pooled across folds. `equal_led` weights each withheld view equally, `equal_ring` averages the six ring means, and `ring1` through `ring6` show the component means. Each fit within a fold shares the same intensity divisor. The divisor can change across folds because the brightest frame may move into the withheld set. Pooled losses average within-fold normalized units. Check paired within-fold comparisons alongside these averages. Views within rings 1–3 tend to be much brighter than views within rings 4–6, so an absolute loss can give the bright views substantial influence even with equal view counts.
- `results/views.csv` contains the paired individual views. `amplitude_mse` is the held-out loss above. `intensity_mse` scores the same calibrated predictions on the original intensity scale. `flat_mse` is the amplitude loss for a constant prediction whose amplitude is the support mean target amplitude, floored at sqrt(0.01). `relative_mse` divides each view's mean amplitude loss by its mean constant-predictor loss, before averaging across views. Values under one improve on the constant reference.
- `results/mask_codes.npy` gives the four support classes, with -1 for excluded pixels. Each `results/foldN/views.json` records normalization and filename order. `held.npy` contains the signed, normalized held-out measurements.
- For each fold and mode, `object.npy` stores the complex object, `pred.npy` stores the uncalibrated predicted intensities, and `parameters.npz` stores training gains and offsets, the pupil's spectral window in FFT order and the pupil cutoff. `fit.json` includes training loss and the standard deviation divided by the mean of white-rectangle intensity. `phases.csv` contains the four separate spatial calibrations per LED and their losses. Timing includes system load.

The heavily overlapping fits, repeated spatial masks, and multiple angles of one chart do not constitute independent replications. Bar contrast or flat-patch uniformity also cannot establish object fidelity on their own. Reserve fresh acquisitions or an independent synthetic test set to evaluate any model-selection rule developed with these data.

## Reproduction

From the pinned ImAGeD checkout, set the path to this directory. The download requires the Hugging Face CLI and can be skipped if the dataset is already available. Choose an empty output directory for a new run. The fitting script skips completed fits in an existing output directory.

```sh
experiment=/absolute/path/to/imaged-heldout
study=20260728-122052-usaf-g9
out="$experiment/reproduced"
hf download rspcunningham/imaged-data --repo-type dataset --revision 0621cefa83db81b4cca588f1a2050c17e14d9926 --include "$study/*" --local-dir datasets
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
uv run python "$experiment/fit.py" "datasets/$study" --output "$out"
uv run --with scipy python "$experiment/score.py" --results "$out" --refresh
uv run python "$experiment/verify.py" "datasets/$study" --results "$out"
```

For a smoke test, add `--folds 0 --modes zero` to the fitting command. To rescore existing predictions without training or downloading raw data, run `python score.py --refresh` in this directory with NumPy and SciPy installed.

The pilot used Python 3.13.5, PyTorch 2.9.1+cpu, NumPy 2.5.5, jaxtyping 0.3.11 and tqdm 4.70.1 on Linux x86-64. Scoring used Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. The repository lockfile selects a different PyTorch build. Numerical differences with other builds are possible. The verification script checks training preprocessing against the repository's own loader and compares six held-out predictions per fit against full-grid Fourier simulation.
