# What drives the bright edge?

[Intervention figure](cause.png) · [Gradient profiles by ring](gradients.png) · [All gradient measurements](tables/summary.csv) · [Local pixel tests](tables/localization.csv) · [Paired trajectory](tables/clamped.csv)

Giving the solver the correct opaque pixels from the start reduced overshoot on every tested edge. The local gradient suggests an indirect mechanism. When the black region transmits too much, the loss favors dimming the neighboring white region. An error confined to those first two white pixels then produces a strong incentive to brighten a strip farther out. The sign of the first effect at the rim itself was opposite the original direct-compensation hypothesis.

![Paired fits and gradient interventions](cause.png)

## Changing the fit from initialization

One synthetic chart, July fold 0 LED angles, no ring 3. The 97 training LEDs used the true pupil, phase, gains and per-LED offsets throughout. No held-out view entered the experiment. The original fit learned sigmoid amplitude with AdamW at 0.1, zero weight decay. For the new trajectory all 51,348 nominally opaque pixels were set to their true amplitude of 0.000001 before fitting and their gradients zeroed on every update. The other initial amplitudes were verified identical. The true mask includes the bars and all opaque squares. This gives the solver prior knowledge of their exact boundaries. It is a diagnostic intervention, not a practical reconstruction method.

| Updates | Original overshoot | Black fixed | Original first two white rows | Black fixed, first two white rows |
|---:|---:|---:|---:|---:|
| 50 | 44.3% | 21.0% | 11.1%, 18.9% | 72.5%, 84.0% |
| 200 | 49.0% | 18.2% | 9.6%, 24.7% | 92.1%, 98.2% |
| 1,000 | 53.5% | 18.3% | 11.0%, 43.4% | 98.1%, 101.1% |

The row percentages are intensity relative to true white, averaged across the middle 45 pixels of each of the 12 plain edges. Overshoot takes the maximum of each line-averaged profile over exterior rows 0–13, divides by the fit's white-patch intensity, subtracts one, then averages over edges. At 1,000 updates the reduction was 35.14 percentage points, with individual reductions from 22.30 to 46.56 points. Using true white instead gave 53.62% versus 18.31%. Training amplitude MSE fell from 9.97 × 10⁻⁷ to 1.11 × 10⁻⁹ in the paired comparison at 1,000.

**Peak of the mean versus mean of peaks.** At 1,000 the peak of the edge-aligned average was 47.52% above true white in the original fit and 1.83% with black fixed. The latter still has individual peaks. All 12 fixed-black peaks fell on the first object pixel entering a new four-pixel sensor block when walking outward, compared with 9 of 12 in the original fit. This observation was made after examining the profiles. Both the nearest-neighbor initialization and the pixel integration use this grid. This experiment does not separate them. [Individual profiles](tables/individual_profiles.csv) · [Grid positions](tables/intervention_edges.csv)

## Changing an existing reconstruction

We computed the negative derivative of the full training loss with respect to physical field amplitude before the sigmoid and optimizer. The loss is mean squared error between predicted and observed square roots of intensity with a 0.01 floor added to each intensity. A positive value favors brightening. The table shows this direction at the original peak row on each edge, averaged over all 12 edges and multiplied by 10⁹. Neither the measurement target nor the location of the scored peak changes between conditions.

| Counterfactual | 50 | 200 | 1,000 |
|---|---:|---:|---:|
| A · Original fit | −0.26 | −0.04 | +0.03 |
| B · Correct black, retain everything else | +4.80 | +3.99 | +3.82 |
| C · Retain only black errors | −10.21 | −6.97 | −5.04 |
| D · True object | 0 | 0 | 0 |
| Correct the first two white rows only | −15.62 | −19.34 | −19.08 |
| Retain errors only in those two rows | +16.14 | +17.45 | +15.66 |

B and C treat the complement of the black mask as the nonblack region, including the mixed and planted structures. Restricting the black mask to the three plain squares reproduced the signs on every edge. The last two rows are follow-up tests motivated by the dark white-side transition seen in the first four. They use only the two exterior rows surrounding the three plain squares. At all checkpoints those rows were disjoint from the original peaks. They are opposing interventions and the effects need not be additive in this nonlinear model.

With only black errors present at 1,000, the negative gradient on the first two white rows averaged −8.29 × 10⁻⁹. Correcting the black region in the existing fit made that value +8.03 × 10⁻⁹. Repairing the two white rows alone made the loss favor dimming the peak on every edge at every checkpoint. This supports a coupled error across the transition. Gradients give local directions, not a complete causal mediation analysis of the optimizer. In particular, fixing black pixels from the start also supplies exact edge locations. The result does not establish sigmoid saturation, Adam, finite bandwidth or a physical model error as the root cause of the real-data halo.

## LED contributions and checks

Each ring contribution includes its original share of the 97-LED loss. Rings 0, 1, 2, 4, 5 and 6 have 1, 6, 9, 18, 27 and 36 training views. At 1,000, with only black errors present, the inner rings favor darkening the peak (−7.99 combined), the outer rings favor brightening (+2.96), and the net is −5.04 in the same units. With black corrected the respective contributions are +7.02 and −3.19. The intact solution contains large opposing ring contributions even when its net gradient is small. [Per-edge measurements](tables/edges.csv)

![Physical-amplitude gradients](gradients.png)

The ring gradients summed to the full gradient with maximum relative L2 discrepancy 2.01 × 10⁻⁷. All 15 central finite-difference directional checks agreed in sign. Each perturbed the 540 original peak pixels together by ±0.002 in amplitude and divided the derivative by 540. The original snapshots reproduced the logged training losses, and the true object produced zero residual. The chain rule through the sigmoid matched the solver gradients to within 1.7 × 10⁻⁶ relative L2. A one-step replay of Adam exactly followed the loss trajectory to tolerance at 50 and 200. The step beyond 1,000 is a diagnostic only. At step 50 the mean gradient favored dimming while the mean Adam update brightened the peak. [Finite differences](tables/finite_difference.csv) · [Adam replay](tables/adam.csv) · [Numerical controls](tables/validation.csv)

The 12 edges belong to three squares on a single noiseless synthetic target. They are paired diagnostics, not independent specimens. All conclusions are conditional on the target, initialization, masks and solver.

## Reproducing the study

Use the parent directory as the working directory. The compact bundle provides measurements, geometry, truth, selected snapshots, optimizer checkpoints, results and plotting scripts. The table checks and plots need NumPy, pandas and Matplotlib. To rerun the solver use Python 3.13, PyTorch 2.9.1 CPU and [ImAGeD at 683f0ef](https://github.com/rspcunningham/imaged/tree/683f0ef2e269ab252b74e49aa83eedc7a52e2dfd). Set PYTHONPATH to the checkout's src directory or install that revision.

```sh
python experiment1/plot.py
python experiment1/check.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiment1/probe.py
python experiment1/strip.py
# Regenerate all intermediate baseline fields for the matched trajectory.
python run.py --arms A
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python experiment1/clamp.py
python experiment1/plot.py
python experiment1/check.py
```

The archive uses states/A for optimizer snapshots. In the original workspace these are in /tmp/phase4/states/A and can be passed to probe.py and strip.py using --state. Run the baseline before clamp.py when using the compact archive. The original baseline used one CPU thread and the new constrained run used four. Floating-point discrepancies across systems are possible.
