# What changes when the direct beam leaves the pupil?

[July reconstruction study](../imaged-july-comparison/README.md) · [Directional sensitivity](../imaged-conditioning/README.md) · [Annotated literature](../imaged-bf-df-literature/README.md) · [Bibliography](../imaged-bf-df-literature/sources.csv)

This study uses the July 28 USAF chart. It excludes ring 3 and its dark frame everywhere. All spatial frequencies below count cycles across the 224 sensor pixels of the reconstruction crop, or 896 object pixels. Four angular splits use the same field of view. Each uses 97 training views and withholds 32. The center LED stays in training.

## How two different peaks can coincide

![Single and double gratings](interference.png)

The camera records the squared magnitude of a sum of complex fields. Within a single exposure, let R be the transmitted reference and S the scattered light that passes the objective. The intensity is

$$
|R+S|^2=|R|^2+2\operatorname{Re}(R^*S)+|S|^2.
$$

With a strong reference, the interference term can be large even when the scattered field is weak. An aligned ring 2 LED passes the direct beam and a diffracted order of a 41-cycle grating. The bright-field image has 41 fringes. With a ring 5 LED, only that diffracted order passes and the intensity is constant. If a second order at 55 also passes, the camera sees 14 fringes. The dark-field view can recover information about the 55-cycle order if the 41-cycle order is known from elsewhere. This is the core idea in [Cao et al., Fig. 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11148160/#Fig2). The diagram uses an ideal hard pupil and discrete plane waves. Different LEDs are imaged separately.

For the original July fit, the extreme bright-field shift is about 16.9 and the learned radius about 25.5. Thus the nominal outer reach of the bright-field views is about 42.4. The dark-field overlap count peaks broadly around 41. The bright-field reference can disappear while many dark-field views still pass the same frequency. The earlier 40–42 peak was measured in **intensity changes on blank patches** with limited spectral resolution. A field frequency and an intensity frequency need not coincide. The edge measurements also span a wider range.

In the [local sensitivity experiment](../imaged-conditioning/README.md), moving an amplitude modulation from 38 to 44 cycles reduces bright-field squared sensitivity 85%, while dark-field changes less than 1%. There is no isolated hole at 42. Scaling many existing complex Fourier coefficients together can be much harder to distinguish from changing the gains. With one amplitude grating at 42, per-LED gain and offset changes absorb 0.32% of the local squared response. For a coordinated rescaling of 37–60 they absorb 67.3%, almost all from gains. For the observed change between steps 200 and 1,000 restricted to that band they absorb 57.4%. For an edit confined to the three bright rims the result is 0.96%. These are local projections at a fixed pupil. The percentages describe specific perturbations and cannot be interpreted as fractions of the halo explained.

The [forward operator](../imaged-july-comparison/vendor/src/imaged/core/forward.py) propagates the whole complex object, squares the field and integrates pixels. The [model](../imaged-july-comparison/vendor/src/imaged/core/model.py) then applies gains and spatially constant backgrounds. The cross term is already present. A coherent stray path would have to enter before squaring. A finite, spatially incoherent LED requires an average of intensities over source points.

## A separate alignment clue in the measurements

![Inferred shifts across the chart](alignment.png)

I measured the bright-field arcs in the Fourier magnitudes of each ring's raw green images. See [Eckert et al.](https://doi.org/10.1364/AO.57.005434) for the optical basis and [Aidukas et al. 2019, Fig. 6c](https://pmc.ncbi.nlm.nih.gov/articles/PMC6520337/#Fig6) for a similar map on a Pi v2 camera. Each window uses dark subtraction, cardinal interpolation of missing green pixels, weighted mean subtraction and a Hann taper. I subtract the mean log-magnitude over LEDs in the same ring at each frequency, smooth at 0.45 cycles, and measure contrast 1.65 cycles inside and outside a nominal 25.5-cycle arc. The score averages 65 angles spanning 0.96π on the outward side per LED. The common displacement grid runs from −12 to +12 in unit steps on each axis. A real image gives a pair of conjugate arcs. I assign the sign using the nominal LED orientation and the model's convention. See [survey.py](survey.py) and [survey results](tables/survey.csv).

At the test crop, ring 1 gives (−5, −5) and ring 2 gives (−5, −4). The original model rendered at 200 and 1,000 updates gives (0, 0) for both rings. In [synthetic controls](tables/simulation.csv) the estimator recovers imposed shifts of (−5, −4) and (+5, +4) within one cycle per axis. This checks the sign convention inside the model.

For each split, I estimated a common radial slope and a two-component translation from only the 15 off-axis bright-field training views at 21 survey positions. I excluded all four windows overlapping the reconstruction crop. The discovery survey used all views, so the analysis is exploratory. At sensor coordinates (x,y), the fitted offset is b + s(x−616,y−616). Across splits s is 0.01643–0.01661 cycles per field per sensor pixel. In the first split the [fit](tables/phase.json) gives (−5.16, −4.15) at (512,360) and an RMS residual of 0.62 cycles per coordinate. Ring 2 still lies inside the nominal pupil at crop center and ring 4 is outside.

[Aidukas et al. 2022](https://doi.org/10.1364/OE.458657) give a plausible explanation. Quadratic phase from finite-distance illumination and a non-telecentric imaging path produces a local tilt that grows with distance from the optical axis. At nominal magnification the 62.5 mm LED distance accounts for about 7% of our slope. If imaging supplies the remainder, the effective sample-to-pupil distance is 4.8 mm. The [derivation and assumptions](../imaged-bf-df-literature/README.md) explain why the estimate is a consistency check. A common tilt can be represented exactly as an object phase ramp and a common quadratic phase can also be absorbed by the free complex object. This measurement alone cannot locate the optical source.

## Replay with a different starting phase

I initialized the object phase to

$$
2\pi\left[\delta_x u+\delta_y v+\frac{224s}{2}(u^2+v^2)\right],
$$

where (u,v) are centered field coordinates in units of crop width and δ is the predicted shift at crop center. The original starting amplitude, loss, optimizer and learnable phase, pupil, per-LED gains and nonnegative backgrounds were retained. All comparisons below use 200 updates. In the first split only, I also reversed the phase sign as a control. The measured sign predicts arc shifts of (−5, −5) and (−6, −5) in the two rings after training, [within one bin per axis](tables/replay_arcs.csv) of the observed values.

![First split replay](replay.png)

The first split illustrates why it matters to keep the three profiles separate. The lower left peak shifts from pixel 8 to 13. Averaging the profiles before finding the maximum can hide peaks that move. The original metric averages the peaks of the three strips in the fixed 0–13 pixel interval, each relative to the same white-patch convention. The sign reversal reduced the first split's mean overshoot to 22.9% but increased the held-out dark-field group 9 error to 0.859 × 10⁻³, versus 0.502 × 10⁻³ originally and 0.327 × 10⁻³ with the measured sign.

### All four splits

| Held-out quantity | Original | Measured phase start | Change | LEDs improved |
|---|---:|---:|---:|---:|
| Full view, all LEDs | 0.828 | 0.644 | −22.2% | 105 / 128 |
| Full view, bright field | 4.300 | 3.196 | −25.7% | 16 / 20 |
| Full view, dark field | 0.185 | 0.172 | −7.3% | 89 / 108 |
| Group 9, dark field | 0.423 | 0.303 | −28.4% | 93 / 108 |
| Three edge regions, all LEDs | 0.781 | 0.771 | −1.4% | 91 / 128 |

Values are calibrated square-root intensity MSE × 1,000. On each withheld LED, gain and offset are fitted on pixels disjoint from those scored. Local scores use separate calibration masks excluding the target regions with a buffer. A withheld view therefore tests spatial prediction conditional on two fitted scalars. The pooled improvement for the full image ranges from 14.9% to 23.4% after omitting any one LED. For dark-field group 9, that range is 26.3% to 29.3%. The improvement in mean edge-region loss can change sign when one LED is removed. See [split scores](tables/split_scores.csv), [all views](tables/all_views.csv) and [paired comparisons](tables/paired_replays.csv).

| Split | Original rim | Measured phase start | Dark-field group 9 before | After |
|---|---:|---:|---:|---:|
| 0 | 33.5% | 44.4% | 0.502 | 0.327 |
| 1 | 30.5% | 38.1% | 0.369 | 0.286 |
| 2 | 20.7% | 31.5% | 0.440 | 0.298 |
| 3 | 28.8% | 33.5% | 0.382 | 0.301 |
| Mean | 28.4% | 36.9% | 0.423 | 0.303 |

**The overshoot increased on all three strips in every split.** The mean area above white in that fixed window also rose, from 1.47 to 1.92 white-normalized pixel units. This measure sums the positive excess on the strip-averaged profile. [Individual peaks](tables/edge_peaks.csv)

The data support better prediction of measurements over the finest bars. Inferring truer amplitude would require independent evidence. The median nominal group 9 bar response averaged across splits actually decreased from 0.159 to 0.148. The splits reuse one specimen and most of the same training angles. The comparison tests sensitivity to initialization at a fixed update budget and leaves open whether the fits would converge to a common result.

## Does this particular direction brighten the rim?

![Sensitivity and signed edge check](mechanism.png)

I rescaled the original complex field's existing coefficients in 37–60 by factors of 0.90 and 1.10, keeping their phases fixed and leaving every other coefficient alone. Radii are rounded to integer cycles exactly as in the directional sensitivity test. I recomputed white-normalized intensity, took the peak of each edge profile and then averaged the individual peaks. This is an image perturbation on frozen solutions. It does not fit gains, impose the parameterization's amplitude bounds or retrain the model.

| Original fit | Band × 0.90 | Unchanged | Band × 1.10 |
|---|---:|---:|---:|
| 200 updates | 24.8% | 28.4% | 32.2% |
| 1,000 updates | 62.5% | 71.7% | 81.3% |

At 1,000 updates, increasing the band raises the peak on all 12 strip and split combinations. The local derivative at the original trough is negative in all 12. The same 10% increase in 26–36 raises the mean peak by only 0.16 percentage points, and in 61–82 by 1.79 points. Scaling 43–82 raises it 10.21 points, so 37–60 is not uniquely implicated. The local derivative using the actual 200-to-1,000 field displacement restricted to 37–60 also brightens all 12 peaks. That displacement uses the same global complex alignment as the [curvature study](../imaged-conditioning/README.md). [Per-strip signs, derivatives and finite edits](tables/signed_rims.csv)

This connects the broad gain ambiguity to a visible artifact. There is a direction that makes the rim stronger and whose measurement signature can be partly absorbed by changing the calibration. It does not show that the fitted gains drove the change, or that the physical source is phase curvature. The next causal comparison would separate the two optical landmarks by changing only the ring 2 angles on a known chart while holding the outer rings fixed, then repeating with independently fixed and free gains. Both generation and reconstruction should use the changed angles. Track blank texture, signed edge profiles and actual group 9 error separately.

## Two alternative explanations checked on archived fits

![Uniform transmission with a fractional tilt](uniform.png)

- **Numerical leakage.** The finite rectangular crop, fractional LED tilts and FFT periodicity leave a small simulated signal from a uniform object even for dark-field angles. At 1,000 steps the outer eight sensor pixels contain a median of 88%, 92% and 94% of that energy for rings 4, 5 and 6. Integer-bin tilts nearly eliminate it. Splitting the object into its complex mean and a residual, the cross term near the edges has a median RMS of 0.52%, 0.34% and 0.059% of predicted intensity, respectively, compared with 59–62% in the held-out bright-field views. The mean-field decomposition depends on phase convention and is only a diagnostic. Removing that component from frozen dark-field predictions changes pooled error by −1.76% at 200 and +0.40% at 1,000. There is no consistent improvement. This leaves open how retraining with different boundaries would affect the fit. [Propagation](tables/propagation.csv) · [Paired tests](tables/paired.csv)
- **Texture at a particular LED's frequency.** [Claveau et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7771892/#F1) found dark-field background errors could induce directional artifacts. I measured power in two white patches at each nominal LED frequency in the change from 200 to 1,000. Opposite LEDs share a frequency axis. Comparing splits with both present against fewer present gives normalized power ratios 1.08, 0.93 and 1.06 in the left patch and 1.06, 0.72 and 0.96 in the reference patch for rings 4 through 6. There is no consistent increase. Axis relabeling sometimes gives a larger effect. This test is sensitive to angle error and the folds omit multiple LEDs at once. [Angular tests](tables/angular_summary.csv)

## Reproduction

Use the sibling [full July comparison](../imaged-july-comparison/reproduce.md) for base inputs, saved fits, code and vendor sources. The raw survey additionally uses the [July captures directory](https://huggingface.co/datasets/rspcunningham/imaged-data/tree/0621cefa83db81b4cca588f1a2050c17e14d9926/20260728-122052-usaf-g9/captures), specifically green frames for rings 1 and 2 and the dark frames for 0, 1 and 2. Set RAW to that directory and optionally set IMAGED_PYTHON to the environment with PyTorch, NumPy and jaxtyping. Analysis uses Python with NumPy, SciPy, pandas and Matplotlib. Building the fast replay requires g++ and single precision FFTW 3 on Linux.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=${IMAGED_PYTHON:-python}
mkdir -p tables
"$p" project.py
python analyze.py
python angular.py
python circles.py "$RAW"
python displacement.py "$RAW"
"$p" simulate.py
python survey.py "$RAW"
sh build.sh
for k in 0 1 2 3; do
  python estimate.py "$RAW" --fold "$k"
  "$p" phase.py 1 "$k"
  if [ "$k" = 0 ]; then "$p" phase.py -1; fi
  "$p" replay_check.py --fold "$k"
  python replay_scores.py --fold "$k"
done
"$p" transfer.py
python validate_arcs.py
python paired_replays.py
python signed_rims.py
python mechanism.py
python figures.py
python replay_plot.py
```

The original PyTorch operator rechecks training loss and produces all held-out predictions. The scoring script checks the original per-view global, edge and group 9 scores against the prior archive. The [conditioning analysis](../imaged-conditioning/README.md) has its own reproduction commands.
