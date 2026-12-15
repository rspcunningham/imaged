# Experiment 2 design

The question is which optimization choices produce or enlarge the bright rim when a sharp, halo-free solution is available. These are exploratory, paired interventions on one noiseless synthetic chart and one angular split. The 12 edges are repeated measurements within that chart. No new real-data fits or physical bandwidth changes are part of this experiment.

Use the same 97 LED training views and 32 reserved views as Experiment 1. Ring 3 is absent. Fit only object amplitude. Keep the exact phase, pupil, LED gains and offsets, sampling, angular positions and loss. Use 1,000 full-batch updates per cell. All methods see the same initial amplitude within an initialization condition. The direct methods optimize physical amplitude with an elementwise projection to [0, 1] after each update. The other two optimize the logits. The optimizer factor is plain gradient descent without momentum versus AdamW with no weight decay, the original Adam betas and constant rates.

The first initialization is ImAGeD's nearest-neighbor central amplitude image. The second uses only that initial amplitude and the original white-patch location. Cap at the white patch's RMS amplitude and blur with a Gaussian of standard deviation five object pixels, with reflected boundaries. This is a one-time change to the initialization. It prevents an initial bright rim, removes blocking and changes the initial edge width. The second comparison tests sensitivity to the whole initialization procedure. It cannot, by itself, identify the effect of any one of those changes. There is no mask, cap at white or blur during training.

## Learning rates

A parameter step of one logit moves amplitude by about 0.25 near mid-transmission, close to the 0.55 clear amplitude. To first order at 0.5, the sigmoid Jacobian appears twice in a GD step. Use 16× the direct GD rate for logit GD. Use the exact original logit Adam rate 0.1, epsilon 1e-8, and a direct Adam rate of 0.025 with epsilon 4e-8 to preserve the local scaling of both the step and the gradient normalization. For GD use 3 times 576² for amplitude and 48 times 576² for logits, since the loss averages over the field. The step size check and 20-update pilots use the original PyTorch solver. Errors and rates away from 0.5 are allowed to differ. There is no claim these settings are globally optimal.

## Comparisons

- Record the original mean of per-edge peaks, white-normalized intensity, at every update. Compare at 50, 200, 500 and 1,000. Also report the mean of the first two exterior rows in true white units, dark amplitude RMS relative to true white in the three unplanted opaque squares, and the peak of the mean profile.
- Compare the same diagnostics at equal training amplitude MSE thresholds from the 1, 2, 5 sequence per decade. Interpolate diagnostics in log loss across the first downward crossing and retain the bracket and nearest observed value for checking. No extrapolation. Separate the rate of progress from differences in the solution at a given training error.
- Check the whole field, the two planted bright shoulders, the six group 9 bar patches and the 32 reserved LED measurements. These are diagnostics only. The known calibration is used for all scores.
- Report all four pairwise contrasts in the factorial design, by start. A change in halo at fixed loss is evidence of a path difference under the tested settings. Changing parameterization also changes how bounds are handled. Do not identify sigmoid saturation separately from projection on this evidence alone.

This record was written after step-size checks and the short PyTorch pilots, while the long fits were starting.
