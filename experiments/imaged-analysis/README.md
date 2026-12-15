# Do the measurements support this detail?

The [study report](../heldout-study.md) gives the findings and research plan. The [reconstruction protocol](../imaged-heldout/README.md) describes the 12 fits and their calibrated predictions. This folder contains the additional analyses. The primary comparison was the mean amplitude error after calibrating each held-out view on separate pixels. The interventions and sensing policies are exploratory analyses developed with these data.

## Reproducing the results

Keep the two directories `imaged-analysis` and `imaged-heldout` alongside one another. The small archive contains the scripts, metadata, charts, per-view and per-region tables, and calibration records. The full archive also contains the fitted objects, predicted images, held-out crops and model parameters. Neither archive duplicates the original raw acquisition. The reconstruction instructions link to its pinned source.

The analyses used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. From this directory run the following to rebuild the derived tables from the included measurements of the interventions. These commands work in either archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python probe_summary.py
python evidence.py
python replay.py
python acquisition.py --manifest inputs/info.json
python figures.py
python check.py
```

To repeat the forward simulations, start from the full archive or regenerate `../imaged-heldout/results` following its README. In the latter case, point the fitting, scoring and verification commands at that directory in a fresh copy with an empty results directory. For fresh local tests, first move the two cached output directories `probes` and `planted` aside. The script uses per-fit JSON marker files to skip completed calculations. Run these steps before the previous commands.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python compare.py
python design.py
python detail_test.py --manifest inputs/info.json --template inputs/mtf_template.json
python detail_test.py --manifest inputs/info.json --template inputs/mtf_template.json --planted
```

The manifest in [inputs](inputs) is from the [July data release](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9). The regions are specified by the [project template](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/figures/mtf_template.json), distributed under the [project license](inputs/LICENSE).

## What the tables mean

**Model comparison.** [models.csv](models.csv) and [by_fold.csv](by_fold.csv) give pooled and within-fold results. [paired_views.csv](paired_views.csv) has one row per model and held-out LED. [pairs.csv](pairs.csv) compares identical views, and [rings.csv](rings.csv) aggregates within radius. The training loss is logged before the last update. The `learned` condition means one background per training LED. Both `learned` and `ring` learn corrections. The main metric is `amplitude_mse`. The alternatives each answer a different question.

- `relative_mse` divides each LED's error by that LED's error under a constant predictor estimated from the calibration pixels. This gives dim measurements more influence.
- `gain_only_mse` fixes the held-out intercept at zero, even for the two models with trained backgrounds.
- `unseen_mse` uses the median gain and median offset of the training LEDs on the same ring. This rule uses no observations from the new LED for calibration. It is evaluated on all 30,976 non-guard pixels, the union of the four query rotations. Angular variation in brightness can make the ring median inaccurate.

**Local edits.** The [effects](effects.csv) table reports pooled effects. The corresponding files ending in `_by_box`, `_by_scale`, `_by_fold` and `_by_ring` separate orientation and element, element, fold and illumination radius. The underlying paired measurements are in [probes](probes) and [planted](planted). The separate `probe_*.csv` tables use the unplanted comparisons only.

1. In each of the 18 existing bar boxes, fit an intercept and sine and cosine to the reconstructed complex field by weighted least squares, using a separable Hann window. Use the specified spatial frequency and axis. Center the fitted wave by its weighted mean, taper it again, then subtract it at full or half strength, or add half of it. Enforce the solver's unit amplitude bound. These are partial local edits, even at the full setting. Perpendicular and white-reference projections of the same size are natural controls. Their magnitudes can be much smaller, so they are weak controls for general sensitivity to edits.
2. Separately transfer the field difference between the original and fully weakened source patch to a matching rectangle centered in the white reference, once for each sign. Clip at the same amplitude bound. Each edit starts from the original reconstruction. The inserted patterns have different strengths. The finest patterns are often weak already, so the across-scale trend confounds strength and frequency. White rectangles overlap heavily.
3. A new calibration for this test uses 20,997 pixels per held-out LED, excluding the image border and all query regions plus a 12-pixel guard. Use the unedited prediction to estimate gain and offset and freeze both, the rest of the object and the pupil for the local edits. Propagate the complex field change through the pupil and form intensity, then score only the corresponding query rectangle. The baseline therefore has the advantage of its own calibration. A stronger test would refit both hypotheses with identical constraints on the training data and calibrate symmetrically.
4. Report 100 times the difference of the two mean errors divided by the original mean error. Each box and view has equal weight. The `predicted_shift` column is the mean squared change in predicted amplitude. It measures the visibility of an edit under the fitted model, even if no real measurement agreed with the original. Positive `delta` means the original predicts the observations better. The `boxes_worse` count uses the sign after averaging across all views and folds for each box.

**Six extra LEDs.** [design.py](design.py) ranks 36 candidates using only geometry, the training object and pupil and training-ring median calibration. For each proposed edit, predict the mean squared difference in amplitude between the two hypotheses in the corresponding box. Select one LED per ring to maximize this forecast. Write the choices to [acquisition_choices.csv](acquisition_choices.csv) before joining to the held-out measurement scores. [replay.py](replay.py) tests whether the original has lower mean loss than the edit on the selected views. Each question has its own six-view budget, after 109 training views, with 150 ms total extra exposure excluding overhead. A success means the original won this comparison. It cannot establish the exact contrast of the actual bar.

- `specific` chooses for this particular edit. `shared` maximizes the average forecast across the 18 boxes for this type of edit. `orientation_only` uses the average forecast for the other eight boxes with the same orientation.
- `axis` picks the LED most closely aligned to the bar's wavevector in each ring. Ties are averaged exactly over all combinations. `random` averages over all 15,552 combinations of one per ring. `all` uses all 36 candidates at higher cost.
- [replay.csv](replay.csv) averages over 18 boxes and four folds per test, with per-fold, per-scale and per-trial files alongside it. The overlapping measurements make these repeated challenges on one target, with no independence assumption. This is an offline replay. Information from these results informed the choice of baselines.

**Geometric coverage.** [coverage.csv](coverage.csv) counts how many times a point is covered by nominal circular apertures on a 1,601 × 1,601 grid, relative to the area covered at least once by all 145 illuminations. This calculation ignores signal, conditioning, soft cutoff and noise. It is only a baseline for future acquisition studies.

## Validation of this run

The four training subsets matched the repository preprocessing exactly. The full-grid simulator agreed with the optimized predictions for 72 sampled views within 4.2 × 10⁻⁷ relative L2 error. The independent NumPy and SciPy calculation in the local tests agreed with all stored base predictions within 5.3 × 10⁻⁷ relative RMS error. A full Fourier transform check for one local edit per fit and test family agreed with the smaller transform to within 3.4 × 10⁻¹⁶ absolute intensity error. The table checks in `check.py` passed for all 12 fits. These checks validate the computation. The physical model can still be wrong.
