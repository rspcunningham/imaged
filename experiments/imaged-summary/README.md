# What we learned from the July images

The revised reconstruction makes the finest bars straighter, reduces the bright rims around dark features and predicts unseen camera images more accurately. The tests still leave open whether the bars are in exactly the right place and why the rims keep growing.

![The original and revised reconstructions after the same training budget](july.png)

## How the experiment works

The camera takes many pictures of the same object. A different small light, or LED, is switched on for each picture. Some shine nearly straight through the sample. Others shine from the side, making tiny details easier to detect.

The software starts with a guess at a single detailed image. It predicts what the camera should see under each light and adjusts both the image and its assumptions about the microscope until the predictions improve. That creates a problem. If the software guesses the lighting wrong, changing the reconstructed image can also make the predictions fit.

We used a July 28 test chart with black bars of different widths. We excluded the entire third ring of lights and its matching dark exposure because of a data issue. Each training image got its own correction for background brightness. In each of four runs we used 97 pictures to reconstruct the chart and held back 32. Each of the 128 off-center lights was tested once. We used separate pixels of each new picture to set its brightness and background before scoring the rest. All the runs cover one part of one physical chart.

## What we tried, in order

| Question | Test and result |
|---|---|
| Does a good fit predict other pictures? | We compared several ways of accounting for background light. Giving each LED its own background helped the training fit. The ranking on new pictures depended on how we adjusted brightness. In a like-for-like comparison, five captures accounted for 47% of the original gap between training and test error. |
| Does training longer improve the image? | From 200 to 1,000 updates the original model's prediction error fell by just 0.9%. The white rim grew from 28% to 72% brighter than ordinary white. Meanwhile the model improved its predictions in the fine-bar regions. |
| Can we just remove the halo? | Erasing it from a fitted image made predictions near those edges 8.3% worse. Penalizing roughness and excessive brightness during training dimmed the rim but left an unnatural dark dip. The old fit had learned to rely on the rim. |
| Is some ringing unavoidable? | Even a perfect reconstruction with a sharp limit on the smallest detail it can reproduce can overshoot a black-to-white edge. A simulation matching the July chart predicted about 16% excess brightness. Its ripple was narrower and stayed roughly constant during training. That explains why some ringing is plausible, but leaves most of the observed growth unexplained. |
| Is the training algorithm responsible? | Large halos appeared even in clean simulations where we knew exactly how the images were made. We tested two update algorithms, changed how brightness was represented and smoothed the initial image. The best change in simulation gave no lasting benefit when repeated on the real July images. |
| Can we remove the scale of detail responsible? | Weakening the range of patterns responsible for much of the halo growth also cut the contrast of the fine bars by 36%. The side-lit photos contain useful detail at the same scale. |
| Can the lighting assumptions drive the halo? | Freezing the brightness estimates of the outer LEDs slowed the halo's growth. Letting them change again sped it up. Using other parts of the chart to set brightness reduced the halo to 18%, but the model could satisfy that rule by assigning almost zero brightness to one LED. We dropped that approach. |
| Are the assumed angles wrong? | Two opposite lights gave very different pictures. Which light was brighter changed across the camera image. The old model predicted the pair in the wrong order and compensated by changing its brightness estimates. We could infer a better starting direction from the training images themselves. |

## What changed in the revised model

The new fits estimate the pattern of lighting directions and the range of angles the lens accepts from the training crop. They use the order and arrangement of the LEDs. They need no measured LED coordinates, lens specifications, chart pattern or calibration area elsewhere on the slide. The input images have already been corrected for exposure and camera background.

We tested all eight combinations of three changes across four runs each. We then ran 16 extra tests to separate the effects of the starting estimate and the controls available during training.

1. **Estimate the direction of the light before training.** Allow a common change in direction and a gradual change across the image. At 200 updates, giving the original training algorithm this starting estimate raised the finest-gap score from 3 of 16 to 16 of 16 in a controlled comparison. Giving the algorithm the same controls starting from zero left it at 3 of 16. We only ran this specific comparison to 200 updates.
2. **Link the brightness estimates for nearby LEDs.** Replace 97 independent brightness multipliers with a smooth rule using six numbers. Background brightness remains separate for each LED. This reduced the halo in 15 of 16 paired comparisons, by 25 percentage points on average.
3. **Allow each LED to shine from a small range of directions.** The software combines four predictions for each light and learns how far apart the directions should be. This improved whole-image prediction in every paired comparison. Its effect on halos depended on the other settings.

When we held back both opposite lights, the original model predicted a brightness ratio of 0.27 before adjusting either LED's brightness. The revised model predicted 6.29. The camera measured 5.06. The revised model gets the brighter light right. Several physical causes could account for that correction, so the result alone cannot establish which hardware values were wrong.

## Where we stand after 1,000 updates

| Measure | Original July model | Revised model |
|---|---:|---:|
| Peak brightness above normal white, averaged across three edges | 71.7% | 40.7% |
| Sideways variation of the finest stripes around a straight line | 0.41 pixels | 0.17 pixels |
| Prediction error on withheld pictures, original set to 100 | 100 | 68.7 |
| Error in the detail inside the finest bars under side lighting, original set to 100 | 100 | 96.1 |

The new model improved 119 of 128 individual predictions. The 31.3% overall reduction compares against the original July fit. The 35.3% reported in the later experiment uses a different starting point that already estimates the basic lighting layout from the images.

**A straight stripe can still be in the wrong place.** We count a gap as correct when it is brighter than both neighboring bars at the expected locations. Using positions estimated from the nearly straight-on photos, the revised fit improves from 9 to 12 of 16 finest gaps. Using a second estimate from an earlier reconstruction, it falls from 16 to 8. Across the broader set of small patterns, the original passes 33 of 48 checks and the revised model passes 25. These are repeated checks on a single chart. The evidence supports better prediction and straighter bars. We still lack a reliable demonstration of higher resolution.

## Experiment records

[Early experiments](../imaged-july-comparison/SITREP.md) · [Ideal sharp-edge simulation](../imaged-july-gibbs/README.md) · [Filtering test](../imaged-july-transfer/README.md) · [Original camera images](../imaged-july-angular/README.md) · [Brightness tests](../imaged-july-radiometry/README.md) · [Final comparisons and data](../imaged-july-factorial/README.md)
