# One pass from 97 exposures

This experiment replaces the learned part of the original CNN with a small transformer. Both estimators take the same ordered 97 green exposures, ignore ring 3 and predict an amplitude image with four times as many samples on each axis. The remaining 32 exposures were kept out of this comparison. The only training images are synthetic. July is a single real acquisition at the simulated nominal geometry.

## Run it

Use the imaged-direct directory. The prediction script needs NumPy and PyTorch. The files ending in .npy contain amplitudes for network outputs and intensities for camera inputs. Squaring amplitude gives intensity.

```sh
python predict.py ../imaged-inverse-demo/views.npy synthetic_prediction.npy
python predict.py ../imaged-july-whole/observations.npy july_prediction.npy
```

To rerun the evaluation from the two saved final checkpoints, install the packages in requirements.txt and run the following command from imaged-direct.

```sh
bash evaluate.sh
```

The visualizations and offline viewer are written one directory up. If Node.js is on the path, the script also checks the viewer's controls and data sizes with a simulated canvas. The archive includes the two original solver outputs for July and the established synthetic baseline as inputs. Evaluation reads these saved fits. It does not repeat the optimization. The archived CNN training script is included for comparison with train.py.

To retrain the transformer, run the following in a fresh copy of the bundle on Linux with at least 16 GiB of memory. This overwrites the transformer's weights and logs in that copy.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FIT_THREADS=3 python -u build.py
bash evaluate.sh
```

The run used PyTorch 2.9.1 on CPU. The simulator renders in four processes into 9.60 GB of shared RAM. Training uses three CPU threads. Floating point libraries, thread count and package versions may affect numerical reproducibility. The replay checks include exact comparisons of the scene manifest and sample counts with the original run.

## What the network does

Each 2 × 2 spatial patch across 97 LED exposures gives 388 numbers. A shared linear projection maps this vector into a 64-dimensional token. Two transformer blocks use eight attention heads, learned relative position biases, pre-normalization, residual connections and a 192-unit feedforward layer. Each head attends within a 4 × 4 token window. The second block shifts those windows by two tokens, allowing information to cross the first boundaries. A linear head predicts one 8 × 8 patch of corrections per token.

Both networks normalize the square root of the measured intensity plus 0.01 with training statistics for each LED. Both add 0.12 times the predicted correction to the enlarged centre amplitude. This base is the square root of the centre intensity after subtracting 0.03 and flooring at zero. Inference floors negative dark-corrected inputs at zero, adds a six-camera-pixel periodic border, removes it at the output and clips amplitude to [0, 1]. The camera simulator is used to make training and evaluation data. Neither learned estimator runs camera simulation, backpropagation, a second model or a refinement loop at inference.

## Matched training

The CNN has 115,552 parameters and the transformer has 113,424. The comparison holds the data and training schedule fixed. Their computation and spatial assumptions differ. The CNN uses sliding filters at every camera pixel. The transformer partitions inputs into patches and windows. It can treat a shifted feature differently simply because of its position in those partitions.

Both use 2,048 scenes from the same eight procedural families, including edges, fine lines, curved structures and gratings. The grating template uses two or four through seven stripes. Partial crops can contain three stripes. Neither test chart was used as a training image. The synthetic test chart was used in earlier work on this training distribution, so the 64 additional scenes help check generalization beyond that chart.

The seed is 1846. Each run uses 10,000 updates of ten 28 × 28 camera crops drawn with the same sampler. The objective is mean squared amplitude error in the central 64 × 64 output pixels. AdamW uses weight decay 0.0001, a cosine schedule from 0.0018 to 0.00012 and gradient norm clipping at 0.15. Each estimator uses its fixed 10,000-update checkpoint. No hyperparameter search or additional training on the chart or July was done for this comparison. The original solver uses 1,000 per-image updates in the main figures.

## Reading the measurements

* **Synthetic.** The true chart is available. The original solver uses the previous amplitude-only arm A with the correct phase, pupil, gains and backgrounds supplied. The networks receive only the exposures. The displayed centre exposure has its known 0.03 background removed. All synthetic display intensities are relative to 0.55 squared. The false halo is the average exterior peak on twelve plain edges relative to a clear patch. Eight additional edges really have an 18% bright rim. Finest error averages the intensity RMSE in the vertical and horizontal group 9.3 patterns. A gap counts if its middle is brighter than both neighboring bars. The gap count ignores the size of the difference.
* **July.** The earlier solver jointly fits amplitude, phase, pupil, LED gains and per-LED backgrounds at nominal LED angles. The centre LED image is green-demosaiced and dark-corrected. All four panels use the same physical white patch and display limits, with each method divided by its own mean white level. The full chart is a 240 × 325 sensor crop from the same 360 × 360 measurements. A single registered crop is used for every method. The default display saturates above 1.3 times white. The alternate display uses the square root up to 2.4 times the reference amplitude.
* **July scores.** The rim is the mean of three exterior intensity peaks above reference white, at the small square and elements 8.1 and 8.6. The zoom also shows the large square for context. The July modulation score takes the magnitude of the sine and cosine components at the expected spacing over two cycles, averaged across both group 9.3 orientations. It allows a phase shift within the sampled area. The bf placement is the prior estimate from bright-field images. The recon placement is an alternative registration. Both are fixed across methods and used only after inference. Strong stripes can be misplaced or distorted. No true high-resolution July image is available. This score alone cannot establish fidelity or calibrated MTF.
* **Controls.** The deletion test re-simulates a missing vertical or horizontal stripe, one at a time. The placement test moves the synthetic amplitude and phase by 0–3 object pixels in each direction, simulates new images and removes the known shift for scoring. The grid test cyclically shifts the unchanged 97-camera stack by 0–7 camera pixels in both directions and undoes each shift on the output. The 16 and 64 placements are correlated copies of one chart. The independent test instead uses 64 additional images from the original eight generator families. Interior scores omit a 24-object-pixel border, using the prior CNN convention.

## Results from this run

| Method | Synthetic false rim | Synthetic 9.3 RMSE | July rim | July 9.3 modulation |
| --- | ---: | ---: | ---: | ---: |
| Centre exposure | — | — | 24.7% | 0.013 |
| Original solver, 1,000 updates | 53.5% | 0.468 | 63.0% | 0.303 |
| CNN | 5.7% | 0.253 | 28.6% | 0.400 |
| Transformer | 17.6% | 0.341 | 9.4% | 0.139 |

The transformer produced a quieter-looking July image with much weaker fine stripes. Using the alternate July registration changed the CNN and transformer modulation estimates to 0.355 and 0.137. Both passed the four-gap check on all sixteen synthetic placements. When a stripe was removed the transformer's predicted intensity rose from 23% to 95% of clear glass for the vertical pattern and from 11% to 87% for the horizontal one. The CNN started at zero for both and rose to 102% and 92%.

On the 64 additional scenes, the CNN had lower whole-field error on 46 and lower interior error on all 64. Whole-field amplitude RMSE averaged 0.0656 for the CNN and 0.0679 for the transformer. Interior averages were 0.0432 and 0.0530. The 64 grid placements of the same synthetic measurements changed the transformer's finest bar error from 0.310 to 0.387. The CNN stayed at 0.253. This shows sensitivity to the grid in this one architecture and training run. It does not isolate the effect of patch size, attention, training budget or token width.

A follow-up stress test shifts the real stack by the same 64 integer translations. Run python july_grid.py followed by python july_grid_scores.py to regenerate july_grid.csv. It uses each model's original white level across translations and scores only interior features, with no ensembling. The temporary arrays of shifted outputs are omitted from the archive.

For the real stack, CNN modulation remained 0.400 over all 64 shifts. Transformer modulation ranged from 0.056 to 0.213, and its rim ranged from 6.8% to 11.0%. Both stayed below the CNN values across the entire tested grid. The chart shifts repeat a single acquisition. Run python grid_figure.py after the two grid scripts to plot the four one-pixel examples.
