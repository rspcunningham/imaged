# ImAGeD background experiment

This is a small exploratory comparison on the [July 2026 USAF target](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9). The aim is to decide which paper is worth writing. All methods use the same observations, with the object, pupil and LED gains refitted for every run. The comparisons describe one crop of one target. They supply no estimate of generalization across acquisitions.

## Reproduce the results

The archive includes the scripts, per-LED measurements, fit summaries and four complex arrays. Extract it and run these commands from a checkout of [ImAGeD at 683f0ef](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd), adjusting the path to the extracted directory. Skip the Hugging Face download if you have the study locally.

```sh
pilot=/absolute/path/to/imaged-pilot
study=20260728-122052-usaf-g9
hf download rspcunningham/imaged-data --repo-type dataset --revision 0621cefa83db81b4cca588f1a2050c17e14d9926 --include "$study/*" --local-dir datasets
uv run python "$pilot/check_flats.py" "datasets/$study"
uv run python "$pilot/solve_pilot.py" "datasets/$study"
uv run python "$pilot/score_pilot.py"
uv run python "$pilot/plot_pilot.py"
```

The scripts write to `results/july_background_pilot` under the working directory. To rescore the bundled objects without running the solver, use the last two commands with `--input "$pilot/results"`. The scoring script requires only NumPy and the repository's template. Plotting also requires Matplotlib. The pilot used Linux x86-64, Python 3.13.5, PyTorch 2.9.1+cpu, NumPy 2.5.5, jaxtyping 0.3.11, tqdm 4.70.1 and four CPU threads. The repository lockfile uses a different PyTorch build, so small numerical differences are possible. Elapsed times include scheduling delays and should be ignored.

## What varied

The crop spans raw rows 248 through 471 and columns 400 through 623, using zero-based coordinates. It includes the template's white reference and group 8 and 9 bars. One patch avoids stitching and fits in CPU memory. The solver trains an 896 × 896 complex object with bounded amplitude and free phase. The 4× sampling ratio is a grid choice, separate from optical resolution. All fits use 145 images, matching dark frames, default exposure correction, a third-order Zernike phase, zeroth-order pupil amplitude, learned pupil radius and positive LED gains. All use 200 full-batch AdamW steps with no weight decay, the repository's amplitude loss with epsilon 0.01, and the essay figure learning rates.

| Name | Background in the predicted intensity |
|---|---|
| zero | Exactly zero, following the override in [figures/naive.py](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/figures/naive.py). |
| frozen | One number per illumination, initialized from the measurements and then fixed. The [initializer](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/src/imaged/core/nuisance.py) takes the larger of the approximate first percentile and 30% of the image mean, with a small positive floor. |
| ring | Seven learned positive scalars, one for the central LED and one for each of six rings. Each starts at the arithmetic mean of the initial offsets for that group. This is an added control implemented in the pilot script. |
| learned | The repository's 145 learned positive scalars, one per LED, with the same starting values as frozen. |

The solver overrides are local to the running Python process. Compared with the original [naive and full figure](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/figures/naive.py), the zero run here still learns the lens and gains. That isolates the effect of the additive term. The pilot uses a smaller crop than the essay's 416 × 416 example.

## How to read the files

- `results/flats.csv` contains the black and white reference means before reconstruction, using the native green Bayer sites after subtracting the mean matching dark and dividing by exposure. For the 108 angles on rings 4–6 the two means have a Pearson correlation of 0.770 after centering each region within its ring. Individual correlations are 0.766, 0.943 and 0.839. These are descriptive. Shared variation could come from stray light, intensity differences, scatter or timing drift. Ring 3 falls at the nominal brightfield boundary.
- `results/scores.csv` contains the white-region intensity coefficient of variation, the solver's final recorded training loss and two descriptive bar scores. The coefficient is the population standard deviation divided by the mean over the [template's](https://github.com/rspcunningham/imaged/blob/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd/figures/mtf_template.json) white rectangle. Lower variation there is consistent with fewer artifacts, but smoothing can also lower the score.
- For the bar scores, the script divides reconstructed intensity by the same image's white mean, averages across the middle 60% of the bar lengths, and fits a constant plus sine and cosine at the nominal target frequency. It reports the fitted sinusoidal amplitude and the median across 12 group 8 regions or six group 9 regions. This quick comparison assumes the nominal pixel pitch and axis-aligned bars. It does not estimate bar phase accuracy, adjust for rotation, correct for black level or establish resolution. Use the full registered evaluation for publication.
- `results/*.npy` contains complex objects. Use `np.abs(obj)**2` for intensity. The corresponding JSON files contain the solver summaries. The displayed strips show the middle 20 of 46 capture rows in the white rectangle with a narrower grayscale range than the target images.
