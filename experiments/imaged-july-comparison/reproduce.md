# Reproducing this comparison

The full bundle includes the July input arrays, masks, original July fields, the new fits, a numerical replay, analysis tables and the two branches of the earlier gain control. Use the scripts from this directory. The study bundle omits large arrays, so use the full bundle for an independent rerun.

## Provenance

- [ImAGeD, commit 683f0ef](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd) is included in vendor/src under its original MIT license.
- [July 28 USAF chart, dataset revision 0621cef](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9). The original study removed ring 3 and its dark exposure before preprocessing. All 129 retained illuminated views share six dark references. The training subset determines its own intensity scale. Center and angular positions are unchanged.
- See [design](design.md) and [spatial analysis plan](frequency-plan.md) for the comparisons. The spatial question arose after seeing a 200-update profile on fold 0. Band selections and checks using the gain-control fits are exploratory.
- Optional import scripts prep.py and refs.py extract arrays and audit records from the earlier imaged-stopping-models.zip, imaged-stopping and imaged-edge-source directories. Those imports have already been done. The input snapshots in inputs/gain_control are from the earlier experiment with fitted gains of rings 4–6 held from step 200, then kept fixed or released at 400. The two step-400 states match.

## Software and commands

The fitting environment used Python 3.13, NumPy 2.5, PyTorch 2.9.1 CPU and jaxtyping 0.3.11. Analysis used Python 3.12 with NumPy, SciPy, pandas, Pillow and Matplotlib. A single Python 3.13 environment with those packages is sufficient. To use different environments set IMAGED_PYTHON to the fitting interpreter. Use bash on Linux. The accelerated version requires g++ and libfftw3f.so.3. The original torch-only path bypasses the C++ extension. No GPU is required.

Run against the saved fits to reproject and analyze them. The cache is regenerated from the saved fields. Each per-view evaluation file is reused while its matching checkpoint and projected data are unchanged.

```bash
export PYTHONPATH="$PWD/vendor/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export IMAGED_PYTHON="${IMAGED_PYTHON:-python}"
bash finish.sh
python attribution.py
python control.py
python scale_figures.py
python viewer.py
```

To refit from the saved arrays, use a separate extracted copy. These commands write the new fits, leaving the archived SN baseline in place. Then run the commands above.

```bash
bash build.sh
"$IMAGED_PYTHON" model.py
"$IMAGED_PYTHON" fit.py 0replay 0SS 0DN 0DS 1DS 2DS 3DS
```

Pass --engine torch to fit.py for the original PyTorch forward and automatic differentiation. The FFTW path uses the original interpolation coefficients and pixel transfer. It evaluates the object, pupil, gain and offset adjoints in C++, then propagates them through the model parameterizations with PyTorch. Each worker holds its own FFTW buffers. Run parallel arms in separate processes. The mode named replay exactly follows the unmodified July parameterization. Training losses at the scored endpoints and all held-out predictions are recomputed with the original PyTorch forward operator for either engine.

## Fields and files

The main snapshots are in results/foldK/ARM/NNNN.npz. Each stores the complex 896 × 896 object, 92 × 92 pupil, 97 relative gains and 97 nonnegative offsets, cutoff, and fit objective. The original archive supplies SN. SS changes the start. DN changes the amplitude representation. DS changes both. In inputs/foldK, observed.npy is an ordered stack of 97 training and 32 held-out views, kxy.npy gives the illumination shifts, meta.json stores the filenames and scale factors, and smooth.npy is the starting amplitude.

- [summary.csv](tables/summary.csv) has the field and predictive metrics for each fit at 200, 500 and 1,000. [pooled.csv](tables/pooled.csv) averages the four paired fits. [factorial.csv](tables/factorial.csv) compares the four combinations on fold 0 only.
- [views.csv](tables/views.csv), [pairs.csv](tables/pairs.csv) and [paired.csv](tables/paired.csv) give raw, paired and summarized errors. Percent changes are variant divided by original minus one. The median is computed after pairing each LED. The pooled percent compares the two mean losses. The groups named outer use rings 4, 5 and 6 only. All CSV losses are unscaled.
- [equal_loss.csv](tables/equal_loss.csv) interpolates in log training MSE between adjacent updates at the first crossing of the original checkpoint's training MSE. Missing entries indicate that level was never reached. This is a comparison of paths through parameter space.
- [audit.json](tables/audit.json) verifies held-out identities, matched starts, training objectives, saved scores and replay. The global phase of the pupil cancels in intensities. Its relative error is also reported after aligning this phase. [adjoint_check.json](tables/adjoint_check.json) compares the accelerated adjoint to torch. Its first probe uses the DS initialization and the latter two use the original model states at steps 200 and 1,000.
- [profiles.csv](tables/profiles.csv) and [three_edges.csv](tables/three_edges.csv) refer to the original three horizontal edges. [flanks.csv](tables/flanks.csv) records geometry for 36 outside edges. [periods.csv](tables/periods.csv) and [period_summary.csv](tables/period_summary.csv) cover usable profiles, alternate strip lengths and smoothing. Fold −1 denotes measurement after averaging the four normalized intensities.
- [white_power.csv](tables/white_power.csv) and [white_peaks.csv](tables/white_peaks.csv) report radial and directional spectra in two blank patches. The entry change is the spectrum of the intensity difference. [optics.csv](tables/optics.csv) gives the frequency landmarks. [coverage.csv](tables/coverage.csv) averages circular pupil intersection counts over directions.
- [contributions.csv](tables/contributions.csv) gives phase-sensitive signed contributions per one-cycle annulus to the change in peak height or peak-to-trough contrast. [bands.csv](tables/bands.csv) sums those values. Positions either use the step-500 extrema at both endpoints or use each endpoint's own extrema. [gain_contributions.csv](tables/gain_contributions.csv) uses the earlier gain intervention with fixed step-400 extrema.
