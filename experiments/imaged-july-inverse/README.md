# Frozen synthetic inverse on the July chart

I used the frozen 10,000-update checkpoint on the 97 real LED exposures matching the training channels in July split 0. Ring 3 was excluded. The network had never been trained on the July images. The two iterative reconstructions each used 1,000 updates with the original July forward model and per-LED backgrounds.

![July comparison](comparison.png)

The one-pass network produced the smallest halo of the three, although its 29.3% rim exceeds the 5.7% measured on the synthetic chart. Its finest bars are bent and fragmented. Starting direct amplitude descent from its prediction increased edge brightness and stripe contrast. Several bright stripes sit where the bright-field registration predicts dark bars.

| Reconstruction | Mean peak above white | 9.3 gaps, bright-field positions | 9.3 gaps, prior reconstruction positions | All 32 held-out views | Finest detail, 27 held-out dark-field views |
|---|---:|---:|---:|---:|---:|
| Frozen network | 29.3% | 0/4 | 3/4 | 0.001071* | 0.000289* |
| Network + direct GD | 154.6% | 0/4 | 4/4 | 0.000695 | 0.000227 |
| Original solver | 67.7% | 2/4 | 4/4 | 0.000688 | 0.000207 |
| Original start + direct GD | 128.5% | 4/4 | 4/4 | 0.000695 | 0.000239 |
| Network start + original solver | 72.2% | 0/4 | 4/4 | 0.000685 | 0.000223 |

Lower is better in the two camera error columns. *The frozen network alone predicts amplitude, so I used flat phase and a nominal pupil to score its camera predictions. The iterative methods fit phase and pupil. All five use the same separate calibration pixels to fit held-out gains and backgrounds.

The direct-GD runs gave the largest rims from both initializations. This comparison changes the amplitude parameterization and optimizer together. It cannot isolate which is responsible or explain the original halo. Network + GD achieved a 0.8% lower training loss than the original solver. Its mean held-out error was 1.0% higher overall and its residual variance in the finest regions was 9.8% higher. These are descriptive results from one split.

The gap count changes when switching between two existing chart registrations. Neither was adjusted to match individual reconstructions. The real chart has no pixel-level ground truth. A higher stripe contrast alone cannot establish improved resolution.

## Inspect and reproduce

- [200 updates](comparison_200.png) · [500 updates](comparison_500.png) · [1,000 updates](comparison.png)
- [Line profiles and rim growth](profiles.png) · [Starting image controls](controls.png) · [All group 9 bars](group9.png) · [Whole crop](full.png)
- [Scores at each checkpoint](comparison.csv) · [Scores by held-out exposure](held_views.csv) · [Protocol and reproduction commands](methods.md)

For a clean replay, extract the archive and run `bash reproduce.sh --check` in the imaged-july-inverse directory with the dependencies in [methods.md](methods.md). Use `bash reproduce.sh --refit` to repeat the four fits with the frozen network.
