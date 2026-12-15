# Which part of the solver amplifies the halo?

[Comparison](comparison.png) · [Reconstruction crops](crops.png) · [Edge profiles](profiles.png) · [Design](design.md) · [Code and data guide](reproduce.md)

**Direct amplitude reduced overshoot under both optimizers and from both initializations.** A halo appeared in every condition. Swapping Adam for ordinary full-batch gradient descent (GD) left the large sigmoid halo in place. The direction of change from 200 to 1,000 updates switched when we changed how the solver represented and constrained amplitude.

The experiment uses one noiseless synthetic target and one angular split. We fit only amplitude with the phase, pupil, gains and backgrounds known. All eight fits used the same 97 training LEDs, with ring 3 excluded. The other 32 LEDs served only for evaluation. The opaque mask was never supplied to the optimizer. We compared direct amplitude projected into [0, 1] after every step with an unconstrained logit mapped through a sigmoid.

![Results at equal steps and equal loss](comparison.png)

## Peak intensity above white

| Start | Method | 50 | 200 | 500 | 1,000 | Change from 200 (pp) |
|:---|:---|---:|---:|---:|---:|---:|
| Original | Sigmoid + Adam | 44.3% | 49.0% | 50.6% | 53.5% | +4.4 |
| Original | Direct + Adam | 37.7% | 31.2% | 29.7% | 28.8% | -2.4 |
| Original | Sigmoid + GD | 45.8% | 49.4% | 51.3% | 55.4% | +6.0 |
| Original | Direct + GD | 32.1% | 30.2% | 29.0% | 28.9% | -1.3 |
| Smooth | Sigmoid + Adam | 40.6% | 44.3% | 45.7% | 48.7% | +4.4 |
| Smooth | Direct + Adam | 30.9% | 22.6% | 20.4% | 20.2% | -2.3 |
| Smooth | Sigmoid + GD | 38.8% | 42.9% | 46.3% | 48.8% | +6.0 |
| Smooth | Direct + GD | 21.8% | 20.2% | 19.7% | 18.8% | -1.4 |

The score is the mean of 12 individual peak intensities divided by the white patch mean, minus one. For each peak we average the central 45 object pixels along each edge of three unplanted squares and take the maximum in the first 14 pixels outside. A sharp, perfect reconstruction scores zero. The original start uses the nearest-neighbor central image. The second start caps that image at its measured white level and smooths it once before training. This removes existing overshoot and changes edge width and grid structure together.

## Equal loss

| Start | Method | Updates to 5 × 10⁻⁶ | Peak | Nearest recorded peak | First two white rows |
|:---|:---|---:|---:|---:|---:|
| Original | Sigmoid + Adam | 205.5 | 49.0% | 49.0% | 17.3% |
| Original | Direct + Adam | 70.0 | 35.2% | 35.2% | 37.3% |
| Original | Sigmoid + GD | 112.3 | 48.1% | 48.1% | 17.6% |
| Original | Direct + GD | 25.1 | 31.9% | 31.9% | 36.4% |
| Smooth | Sigmoid + Adam | 219.0 | 44.8% | 44.8% | 16.4% |
| Smooth | Direct + Adam | 67.5 | 27.4% | 27.5% | 34.6% |
| Smooth | Sigmoid + GD | 113.7 | 42.0% | 42.0% | 17.1% |
| Smooth | Direct + GD | 25.9 | 21.6% | 21.6% | 36.5% |

The threshold is a common point in the sequence of loss levels in the design. The reported values use linear interpolation in log MSE between consecutive updates at the first downward crossing. The nearest observed estimate checks sensitivity to interpolation. All available thresholds and bracketing values are in [by_loss.csv](tables/by_loss.csv).

### Reduction from switching to direct amplitude, in percentage points

| Start | Optimizer | At 1,000 updates | At MSE 5 × 10⁻⁶ |
|:---|:---|---:|---:|
| Original | Adam | 24.7 | 13.8 |
| Original | GD | 26.4 | 16.2 |
| Smooth | Adam | 28.5 | 17.3 |
| Smooth | GD | 30.1 | 20.3 |

![Common scale intensity crops](crops.png)

## Where the error goes at 1,000 updates

| Start | Method | Core RMS amplitude | Inside two rows | Outside two rows | At zero | Trough |
|:---|:---|---:|---:|---:|---:|---:|
| Original | Sigmoid + Adam | 6.91% | 2.2% | 27.2% | 0.0% | 14.5% |
| Original | Direct + Adam | 0.80% | 6.2% | 53.4% | 80.4% | 7.0% |
| Original | Sigmoid + GD | 5.61% | 1.8% | 32.1% | 0.0% | 15.9% |
| Original | Direct + GD | 0.64% | 5.8% | 56.2% | 84.2% | 6.7% |
| Smooth | Sigmoid + Adam | 6.93% | 2.2% | 26.4% | 0.0% | 14.2% |
| Smooth | Direct + Adam | 0.81% | 6.1% | 52.4% | 79.6% | 5.8% |
| Smooth | Sigmoid + GD | 5.61% | 1.8% | 31.8% | 0.0% | 15.4% |
| Smooth | Direct + GD | 0.61% | 5.9% | 56.2% | 83.9% | 5.5% |

The core RMS is amplitude in the central 39 × 39 pixels relative to true clear amplitude. Inside and outside are mean **intensities** in the two rows on either side of the true edge relative to true white. Their targets are 0% and 100%, respectively. At zero measures the fraction of all pixels in the three opaque squares sitting exactly at the lower bound. The trough is measured over rows 12–24 outside the edge relative to the fitted white patch.

Direct fits recovered much darker interiors and brought the first two nominally white rows closer to white. The last two nominally black rows were brighter in the direct fits. A single average over the whole black square obscures these opposing effects. The edge still has finite width. The first two exterior rows are the rows whose isolated errors pushed the rim brighter in Experiment 1.

![Mean edge profiles and interior amplitude](profiles.png)

## Prediction and object fidelity at 1,000 updates

| Start | Method | Train × 10⁶ | Held out × 10⁶ | Intensity RMSE | G9 RMSE | Planted excess |
|:---|:---|---:|---:|---:|---:|---:|
| Original | Sigmoid + Adam | 0.9975 | 1.0874 | 0.1816 | 0.4421 | 10.4% |
| Original | Direct + Adam | 0.0229 | 0.0290 | 0.1186 | 0.3065 | 12.6% |
| Original | Sigmoid + GD | 0.5821 | 0.6450 | 0.1831 | 0.4543 | 12.3% |
| Original | Direct + GD | 0.0115 | 0.0156 | 0.1168 | 0.3066 | 11.9% |
| Smooth | Sigmoid + Adam | 1.0298 | 1.1222 | 0.1799 | 0.4404 | 11.5% |
| Smooth | Direct + Adam | 0.0241 | 0.0303 | 0.1133 | 0.2987 | 13.8% |
| Smooth | Sigmoid + GD | 0.5832 | 0.6464 | 0.1797 | 0.4533 | 10.5% |
| Smooth | Direct + GD | 0.0107 | 0.0147 | 0.1104 | 0.3049 | 13.2% |

Train and held out are mean squared errors in square-root intensity, computed with the original ImAGeD code and true calibration. Intensity RMSE uses known true white over the full chart. G9 is the mean intensity RMSE in the six fine-bar regions after normalizing by the fitted white reference. Planted excess is the difference in mean peak between the two deliberately rimmed squares and the three ordinary squares. Its target is 18 percentage points. These checks guard against mistaking simple blur or removal of all bright details for recovery.

## What the intervention isolates

For GD, a sigmoid with amplitude a = σ(z) gives an approximate amplitude update −η [a(1−a)]² ∂L/∂a. We chose a logit learning rate 16 times the direct rate, so the two first-order steps agree at amplitude 0.5 away from a bound. At amplitude 0.05 the sigmoid step is only 3.61% as large for the same physical gradient. At 0.01 it is about 0.16%. This calculation describes plain GD. Adam's adaptive denominator and stored moments change the dynamics.

This is evidence for amplification by the combined parameterization and bound handling. Projection can put a pixel exactly at zero, while sigmoid attenuates motion near the bounds. The experiment changes both properties together. It does not establish how much is due to either one, identify the origin of the remaining halo, or establish that the physical data have the same mechanism. Rates were locally matched after a stability check and held constant across starts. No claim is made about every possible learning rate. The 12 edges are paired checks on a single chart.

## Numerical checks

All eight runs completed 1,000 updates with identical initial amplitude arrays within each start. The first 20 steps of each accelerated trajectory were checked against PyTorch pilots. Maximum differences were 1.36e-06 in relative loss and 1.06e-05 percentage points in overshoot. The largest relative loss discrepancy against the original forward model at the 48 independently rescored checkpoints was 1.21e-05. The largest relative amplitude difference over the seven stored original baseline checkpoints was 1.6e-07. See the [numerical checks](tables/validation.csv) and [reference replay](tables/replay.csv).
