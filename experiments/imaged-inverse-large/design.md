# Comparing learned inverse models

Question. Can a network trained on a much wider distribution recover the original synthetic chart, specifically its plain edges, genuine bright shoulders and finest bars?

## Planned comparisons

The main result is the direct output of the network on the 97 input images. Train the same 115,552-parameter CNN on 2,048 new scenes spanning eight families. Preserve the original amplitude loss, AdamW schedule, seed and 10 patches per update. Compare the original 80-scene fit at 2,000 updates with a new 2,000-update fit, and independently train each dataset from scratch at 10,000 updates. Each horizon gets its own cosine schedule. The 10,000-update checkpoint is fixed in advance. The intermediate saved checkpoints are for diagnostics. Do not select weights using the test chart.

The new scenes use a different generator as well as more examples. This tests the combined change in training data. It cannot separate variety, size, presence of generic gratings and other distribution changes. The old data are float32, and the large collection is cached in float16 after subtracting the known offset in square-root units to preserve dim signals. Both train in float32. The original simulator, chart, camera configuration, view split and omitted third ring remain the same. The chart was used in previous experiments and informed the question. Its images, layout, numbers and masks are excluded from supervised training. Training gratings have 2 or 4–7 lines at random widths, pitches and angles. Adjacent or partially visible structures can still make groups of three in crops.

## Evaluation

- Report whole-image amplitude RMSE, mean fine-bar intensity RMSE over the six original group 9 boxes, and separately the two finest 9.3 patterns. Intensities use true white. Use the actual object grid and target coordinates with no shift search.
- Measure the original halo score on 12 plain edges. It averages the peaks from the first 14 pixels outside each edge, divided by the reconstructed white reference and expressed as excess above white. Keep the separate eight real bright-shoulder edges and their 18% intended peak. Compare to a control rendering with those shoulders deleted.
- Read five levels across each triplet, bar / gap / bar / gap / bar. Average the central half of each stripe width and the central 1.2 pitches of its length. Count a gap only if it exceeds both adjacent bars. Report the weakest margin, including a check with a 20%-of-white threshold, and the actual shape of the intensity curves. Re-render after deleting each central bar separately to test whether predictions respond to its presence in the measurements.
- Compare with conventional direct gradient descent at 1,000 steps. Also refine the two long-run CNN outputs for the same budget using the correct simulated phase. These are secondary to the direct network output.
- Inspect error on 64 fresh simulated scenes from the new families. This is an in-distribution check for the expanded data. Distinguish reconstruction of simulated amplitudes from real data or unknown-phase recovery.
