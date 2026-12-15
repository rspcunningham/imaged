# Reproducing the larger learned inverse experiment

The package contains the training generators, inference code, all five network weights, simulated chart measurements, reconstructions, numerical profiles, training logs, and the ImAGeD forward model. The large training bank is regenerated in RAM from its seeds. Work in a fresh extraction when recomputing results, as outputs are written alongside the scripts.

## Running the code

Keep the four neighboring directories together. Start in `imaged-inverse-large`. The scripts assume Linux and a Python environment with the packages in `requirements.txt`. Training and inference here used Python 3.13 with CPU PyTorch 2.9.1, NumPy 2.5.5, jaxtyping 0.3.11 and tqdm 4.70.1. The plotting environment used Python 3.12, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. A single environment with all packages can also be used. If two environments are needed, set IMAGED_PYTHON and ANALYSIS_PYTHON to the respective Python executables.

- `bash reproduce.sh --figures` runs the cross-checks, recomputes the paired profiles, and draws the figures from saved data.
- `bash reproduce.sh --replay` also applies every network to the chart, the bar and rim edits, and 16 chart placements. It reevaluates the preplanned networks on the 64 held-out simulations. This is the default. It uses the saved gradient descent outputs.
- `bash reproduce.sh --refine` additionally recomputes the two 1,000-step refinement runs. This requires g++, the FFTW single precision shared library (libfftw3f.so.3).
- `bash reproduce.sh --train` regenerates the 80 original scenes, trains the 80-scene long control, generates 2,048 new scenes, trains the short and long large models and the exploratory 80-scene subset, then runs the evaluation and refinement steps. The original pilot model remains frozen as the historical reference. Its training source is in `../imaged-inverse/learn.py`. The new runs used one CPU thread for both small runs and two for training on 2,048 scenes. Allow at least 16 GB RAM and about 1 GB of scratch space for the old training cache. The cache defaults to a new temporary directory unless INVERSE_CACHE is specified.

Training uses seeded NumPy and PyTorch generators. Tiny numerical differences can affect optimization across machines. Saved checkpoints allow model comparisons without retraining.

## Experimental design

The direct model maps 97 aligned, 144 × 144 camera intensities to one 576 × 576 amplitude field. The input is transformed using the square root of intensity plus 0.01. The CNN contains 115,552 trainable parameters. A 1 × 1 convolution mixes the 97 exposures into 48 channels. Five 3 × 3 convolutions with SiLU activations feed a final 16-channel convolution. Pixel shuffle converts those channels to the 4× finer grid. A residual is added to an upsampled center-view estimate, after subtracting that view’s known background. The output is limited to [0, 1] for evaluation. All networks use this same structure.

The forward simulator is fixed to the original noiseless chart experiment with July illumination geometry, known lens and known offsets. Ring 3 stays out. The 32 additional illuminations are withheld from the network and from fitting. The CNN never receives the chart phase. The true phase is used in simulation, in rendering predicted amplitudes for camera error, and in the separate iterative baselines and refinement. This setup cannot establish recovery for an unknown microscope.

### Training data

The original generator made 80 scenes with mostly rectangles and disks, plus varying opacity, phase, and occasional bright shoulders. The new generator covers eight families equally, with varied combinations of texture, soft edges, thin lines, curved threads, rings, repeated stripes, phase, and real bright or dark rims. Each scene contains many individual objects. The grating generator uses two or four through seven lines, at randomized periods between 8 and 33 object pixels. A crop or an overlap can still show three lines. The chart layout, bar coordinates, object and observations were excluded from supervised examples. The research question and scene families were informed by previous runs on this chart.

The large set uses indices 0–2,047 and the independent set uses 30,000–30,063, with seed 991043 plus the index. The manifest contains SHA-256 hashes of the exact float32 amplitude and phase arrays. The large and new-subset caches store signals as float16 deviations from the known background in the square-root domain and amplitudes as float16. The original set uses float32. The networks train in float32. The 80-scene exploratory subset uses the first ten images per family, keeping the cache format the same as the large set.

All models use ten random patches per update. Each 28 × 28 camera patch contributes a central 64 × 64 object patch to the amplitude mean squared error. The seed is 1846. AdamW has weight decay 0.0001, a gradient norm limit of 0.15, and cosine learning rate decay from 0.0018 to 0.00012. The 2,000- and 10,000-update runs start independently with the same seed and use their own full schedules. Intermediate weights from the long runs are diagnostic only. See `design.md` for the plan written before the expanded results. The 80-scene new subset, placement sweep and detailed paired rim profiles are exploratory follow-ups.

### Reading the scores

- Field error is root mean squared error (RMSE) on the amplitude field. All bar and edge visualizations use intensity, obtained by squaring amplitude and dividing by the true white intensity, 0.55². The displayed grayscale scale is shared, from 0 to 1.70. True white appears gray to leave room for overshoot.
- The original halo metric averages intensity over the central 45 pixels along each edge, takes the maximum within the first 14 exterior rows, averages peaks across 12 plain edges, then divides by the reconstructed white reference and subtracts one. The real-rim score uses eight edges with an 18% planted peak at exterior pixel 7, counting the first exterior pixel as 0. Mean profiles use true white. The average peak can exceed the peak of the mean curve.
- For paired rim testing, only the added brightness is removed before rerendering the input photos. The response at pixel 7 averages the predicted change across those same eight edges. Peak locations in `paired_summary.csv` refer to the mean profile.
- Bar error averages intensity RMSE over the specified boxes at fixed coordinates. The `fine` columns use all six patterns in group 9 and the `finest` columns use only 9.3 in both directions. Each box extends 1.35 periods from center, rounded up. A gap passes when its mean is brighter than both neighboring bars. The stronger test requires a margin above 20% of white. Bars and gaps are sampled in the central half of each stripe width and the middle 1.2 periods along the bars. X means a horizontal scan across vertical bars. Y means a vertical scan across horizontal bars.
- Each edited chart is passed through the full simulator again. Deletion removes one middle bar while leaving everything else in place. The ideal middle intensity changes from 0 to 1. The 16 placement checks shift the entire amplitude and phase together by 0–3 object pixels in both axes, covering the possible offsets within a camera pixel. Scoring reverses the exact applied shift. No offset is optimized. These are repeated measurements of the same chart.
- Camera error is mean squared error in square-root units averaged over input or withheld exposures. Gradient descent minimizes this quantity on the 97 inputs. It uses the true phase and a [0, 1] amplitude constraint. The network instead learns from amplitude labels across scenes. A smaller camera residual does not guarantee smaller edge or bar errors.

### Result keys

| Key | Reconstruction |
| --- | --- |
| pilot | Original network trained on 80 scenes for 2,000 updates |
| subset2 | First 80 expanded scenes for 2,000 updates |
| large2 | All 2,048 expanded scenes for 2,000 updates |
| pilot10 | Original 80 scenes for 10,000 updates |
| large10 | All 2,048 expanded scenes for 10,000 updates |
| original | Original sigmoid and AdamW fit after 1,000 updates |
| smooth | Direct gradient descent from a smooth start after 1,000 updates |
| pilotgd, pilot10gd, large10gd | The corresponding learned amplitudes followed by 1,000 gradient updates |

The CSV files include full-precision results. `scores.csv` combines chart scores. `deleted.csv`, `bars.csv`, `paired_summary.csv`, `placement_summary.csv` and `independent_summary.csv` give the controlled comparisons.
