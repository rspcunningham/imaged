# Checkpoint experiment

This is a follow-up on the July target in the ring 3 exclusion study. All scoring uses the per-LED background model. The chart and four angular splits have been explored before. There is no new independent acquisition.

## Plan set before examining the validation curves

- Replay each fit with unchanged initialization, optimizer, full-batch objective and learning rates. Save each of 53 checkpoints between initialization and 1,000 updates. Check that the 200-step results reproduce the previous fits.
- Use the same center-derived intensity scale for **scoring** all folds. Keep the optimizer's training-only normalization for the **fit** so that this extends the earlier experiment. All plots of matched prediction use identical affine fitting and pixel masks for views in and out of training.
- Track the actual optimization loss at every step and mean matched prediction losses across 96 noncentral training and 32 unseen illuminations per fold at checkpoints. Compare 200 and 1,000, describe the minimum and subsequent trajectory, and show all folds. Check the individual rings, the ratio to a flat image, white-patch variation and bar response. Never use the center for a prediction comparison. It always initializes the reconstruction.
- The full held-out curve is descriptive. Its minimum would be a biased estimate of the benefit of choosing an iteration. Within each fold, divide withheld angles into halves A and B by alternating within a ring. Reverse the assignment in ring 2, so each half has 16 views. Choose the checkpoint with minimum mean amplitude MSE on A, evaluate on B and reverse the roles. Resolve ties in favor of the earliest checkpoint. Compare to fixed 200 and 1,000 on those same scoring views. This checks a choice made after seeing the trajectory. It does not claim online compute savings.
- A sustained increase in unseen error alongside improving training loss is evidence for overfitting to the fitted measurements. A plateau or a few spikes alone is inconclusive. The setting is prediction of calibrated images of one specimen under new illumination. Unseen-image error does not by itself measure object fidelity or generalization to other scenes.

## Additional comparators

After setting up the main experiment, the literature review pointed to Wang et al. (TMLR 2023), [Eq. 3 and Algorithm 1](https://arxiv.org/abs/2112.06074). We include a **sampled moving variance** comparator. On the uniform 25-update grid beginning at initialization, compute the mean pixelwise variance of the fitted object intensity over the latest five saved reconstructions (100 steps between first and last). Keep the latest image of the lowest variance window and stop searching after 100 updates without improvement. If the rule has not fired by the end, mark this and report the best so far. Their method uses 100 consecutive outputs and 1,000 steps of patience. This is a checkpoint-based adaptation. We also record the best training objective checkpoint up to the 1,000-step budget.

## Exploratory controls added during the first fit

To separate prediction from estimating new camera parameters, test the training ring's median gain and offset, and the arithmetic mean of the two adjacent fitted gains and offsets at the same radius. Each strict predictor uses zero new image pixels for calibration, and scores all 30,976 non-guard pixels. For a simple image baseline, average the two immediately adjacent observed images on the same ring, clip negative predictions at zero and fit the same gain and offset on support as for the learned model. These additions were motivated by the related work search. They are secondary analyses.

To assess how sensitive a validation choice is to which views are available, also replay 2,048 randomly partitioned pairs of equal-size validation and scoring sets per fold. Preserve each ring's planned counts and reverse the two directions. These partitions reuse the original captures. Their spread measures dependence on the partition and should never be interpreted as sampling uncertainty across scenes.

## Local check added after viewing the first fold

The bar response and texture in the white region both rose in the first fold. To check whether the global score reflects all parts of the target, we also report local prediction on fixed chart regions. Use the existing 12 group 8 and six group 9 rectangles and the whole white reference rectangle. For a held-out view fit one gain and offset using pixels at least 12 pixels clear of all these boxes and the frame edge. Use these parameters for every query box. Average equally within each group over boxes, then over withheld angles and folds. Check the two-neighbor image baseline on the same support and query regions. There is no independent reference for true modulation. This analysis is exploratory.

## Additional controls after the second fold

The two-neighbor prediction performed well at step 200. To check its dependence on angular proximity, average pairs centered on the test LED at offsets of two or three LED spacings, and separately average every training view on the same ring. The angular spacing varies by ring. The same support calibration and query rule applies to all. Also record the prediction from the adjacent pair without any test calibration. The fitted reconstruction continues to use its original training set, including the nearest neighbors. This exploratory comparison varies only which observations the direct image predictor can use. A genuine spatial gap experiment would require new fits.

For the three calibration policies (test support, adjacent fitted parameters, median fitted parameters), choose a checkpoint on one half of the withheld views, then score that choice under each policy on the other half. Reverse the halves and pool. This comparison is exploratory.

## Diagnostic after the third fold

To assess whether a few unusually large changes dominate the mean, compute the pooled minimum after omitting each LED from the score. Also tabulate the effect of removing the largest absolute loss changes between 200 and 1,000, ranked in hindsight. Neither operation changes the fits. All 128 test LEDs remain in the reported results. A per-LED minimum across the saved trajectory is an unrealistic lower bound that lets the evaluation LED choose its own best checkpoint.

## Exploratory split designs

The fourth fit was running when the angular interpolation control motivated two alternative splits. Hold the same number of images out of each ring in short contiguous blocks or a quadrant. For these alternatives calculate only frequency coverage and a direct interpolation baseline, with the two nearest training images bracketing the missing LED weighted linearly by nominal angle. Both alternative designs reuse the same acquisition. They do not provide held-out reconstruction results for an angular gap.
