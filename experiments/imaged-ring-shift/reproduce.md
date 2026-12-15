# Reproducing the ring 2 sweep

The study uses the pinned [ImAGeD source](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd) in vendor/src, the chart generator, LED wavevectors and angular split supplied here. The main study has no external data dependency. The separate comparison to already completed real reconstructions uses the sibling imaged-july-comparison archive only if rerunning july.py. The precomputed real-data results are in tables/july.csv.

## Files

- [Initial design](design.md) and [methods](methods.md)
- [Geometry](tables/geometry.csv), [angular coverage](tables/coverage.csv), [reconstruction comparison](tables/comparison.csv) and [all metrics](tables/summary.csv)
- [Per-edge observations](tables/edges.csv), [edge profiles](tables/profiles.csv), [bars](tables/bars.csv) and [field bands](tables/bands.csv)
- [Frequency maxima](tables/peaks.csv), [signed contributions](tables/signed.csv) and [radial spectra](tables/spectra.csv)
- [Edits](tables/edits.csv), [means by gain setting](tables/edit_means.csv), [additional coefficient substitutions](tables/hybrids.csv) and [held-out error by ring](tables/held_by_ring.csv)
- [Independent simulation check](tables/direct.csv) and per-position check, test and intervention tables

Codes pos-100, pos-050, pos+000, pos+050 and pos+100 refer to the five placements from inward to outward. Each results subdirectory includes the loss trajectory and complex fields. The full archive includes all nine saved checkpoints per fit and generated images. The lightweight report uses the precomputed tables and includes the offline viewer.

## Environment

Linux with single-precision FFTW 3 (libfftw3f.so.3) and g++. The fit used Python 3.13 with NumPy, PyTorch 2.9.1 CPU and jaxtyping. The analysis used Python 3.12 with NumPy, pandas, SciPy, Pillow and Matplotlib. One Python environment including both sets of packages will also work. Set IMAGED_PYTHON if using a separate interpreter containing PyTorch. No network access or GPU is needed. The full sweep is CPU intensive. Use a fresh directory to keep the delivered files unchanged.

## Commands

Run from this folder. To regenerate only the figures and viewer using the fitted archive, run the last two commands. The analysis scripts assume Bash and write CSVs to tables. The build produces native binaries tuned to the host.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/vendor/src"
export IMAGED_PYTHON="${IMAGED_PYTHON:-python}"
bash launch.sh
bash midpoints.sh
"$IMAGED_PYTHON" audit.py --truth
bash finish.sh
bash analyze.sh
# Optional with the original July fits alongside this study
# python july.py
python summary.py
python figures.py
python viewer.py
```

The FFTW operator uses the ImAGeD pupil, complex tilt interpolation weights, oversampled FFT, pixel integration and their adjoints. Starting gradients are checked on the original model. The verification stage recomputes the saved training objective and test predictions in PyTorch. The supplementary edit test uses a forward-only FFTW implementation checked against PyTorch on each 1,000-update model. The inward endpoint of the delivered edit table used PyTorch directly. Small changes in optimization trajectories can occur from different FFT kernels or numerical precision. All preprocessing, simulations, fits and scores use only the specified chart and angles. Archived pilot options in the code are not required to reproduce the tables.
