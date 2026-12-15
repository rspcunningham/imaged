# Reproducing Experiment 2

The starting point is [ImAGeD commit 683f0ef](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd). The reconstruction code and raw physical data in the earlier workspace were left unchanged. All measurements here are synthetic.

The archive contains the measurements, split, LED coordinates, diagnostic and fitting code, traces, sampled physical amplitudes and figures. The original amplitude-only snapshots are supplied for verification at selected steps. The archive omits the compiled acceleration library. The plain PyTorch implementation needs no compilation.

## Inspecting the results

The following commands start in the parent directory containing run.py and experiment2. The analysis requires NumPy, SciPy, pandas and Matplotlib. The checks reuse the stored measurements and validation outputs. No optimization runs in this block.

```sh
python experiment2/compare.py --final
python experiment2/diagnose.py --final
python experiment2/audit.py
python experiment2/figures.py
```

## Running the fits

Use Python 3.13 with the project revision above on the import path, PyTorch 2.9.1 CPU, NumPy and SciPy. Start from a fresh extraction to keep original outputs for comparison. The fits write into experiment2/fits. The example is sequential. Workers on different methods can also run concurrently.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiment2/start.py
python experiment2/calibrate.py
for method in sa da sg dg
do
    python experiment2/fit.py native_$method smooth_$method --engine torch
done
python experiment2/evaluate.py --final
```

The implementation used for the full comparison is the accelerated CPU option. On Linux with g++ and the single-precision FFTW 3 shared library, run the next two commands and replace the torch engine in the loop above with fast.

```sh
sh experiment2/build.sh
python experiment2/fast.py
```

The compiled function uses the original interpolation coefficients, pixel-averaging transfer function, pupil, phase, gain and background arrays from the PyTorch model. It applies the same linear optical transforms, computes intensity and the square-root loss, and applies the corresponding adjoints in reverse order. It is specialized to the 576 by 576 object, 144 by 144 sensor, 70 by 70 pupil window, 97 LED arrangement and float32 arithmetic used here. Both engines use PyTorch for the amplitude coordinates, optimizer and box projection. Numerical differences from floating-point summation and FFT libraries are expected. The validation script recomputes training and held-out predictions through the original model. The 32 held-out views use the known gains and offsets. They never enter optimizer updates.

To reproduce the short validation pilots independently, rerun each combination with the torch engine, --steps 20 and a separate --root. The pilots directory contains the resulting traces used by audit.py. Run the inspection commands after fitting. The companion CSVs can also be read directly.

## Output guide

- [by_step.csv](tables/by_step.csv) and [by_loss.csv](tables/by_loss.csv) give paired comparisons. The latter records the two consecutive samples bracketing each threshold. Missing crossings are omitted. Training MSE is the mean squared difference in square-root intensity, adding 0.01 to predicted and target intensities before taking roots.
- [step_contrasts.csv](tables/step_contrasts.csv) and [loss_contrasts.csv](tables/loss_contrasts.csv) give pairwise differences and the difference of those differences. Signed halo values are fractions of the fitted white intensity. Multiply by 100 for percentage points.
- [diagnostics.csv](tables/diagnostics.csv) contains whole-image errors, opaque-core and first-row measurements, planted shoulder response and bar scores. The core covers the middle 39 by 39 pixels of each of the three plain 71 by 71 squares. The two rows inside and outside each edge are scored over a 45-pixel span. The first two exterior rows should each have intensity 1. The shift from the true step is measured via a linearly interpolated 50% crossing. The G9 score is the mean intensity RMSE over the six known horizontal and vertical group 9 patches after white normalization.
- [edges.csv](tables/edges.csv), [grid.csv](tables/grid.csv), [profiles.csv](tables/profiles.csv) and [bars.csv](tables/bars.csv) contain individual measurements. The main peak is the mean of the 12 per-edge peaks on the first 14 exterior rows. The peak of an averaged profile can be smaller when the locations differ. The planted target has a genuine 18% bright shoulder. The excess_planted column is the mean planted peak minus the mean plain peak.
- [validation.csv](tables/validation.csv), [held_led.csv](tables/held_led.csv), [replay.csv](tables/replay.csv), [audit.csv](tables/audit.csv) and [backend.json](tables/backend.json) contain the original-solver checks, reserved view scores, original baseline agreement and short pilot comparison.
- Each run directory contains its settings, full trace in trace.csv and representative amplitude arrays in NPY format. Within each name, sa and sg use sigmoid with Adam and gradient descent, respectively. da and dg use the same optimizers with direct projected amplitude.
