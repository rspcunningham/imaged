# Can a network learn the inverse of ImAGeD?

**Yes, it can learn a useful estimate. Two separate difficulties appeared in the original gold-standard experiment.** The simulator loses some information, and the optimizer also left a strictly better solution available. A small network trained on other synthetic images helped with some of the second problem. Its most visible mistake illustrates the first risk of learning from examples. It sometimes prefers a familiar-looking shape to a surprising one.

## What the backward pass actually computes

Suppose the original object is x and the photographs are y = f(x). Let u be the current guess. A backward pass through half the squared prediction error gives

    gradient = J_f(u)ᵀ [f(u) − y]

Here f can include the stabilized square-root transform used in the experiment. The bracket is what the model got wrong in the photos. The matrix tells us how each object pixel would affect those photos at the current guess. Backpropagation combines those pieces to tell us how to improve the guess locally. A derivative measures sensitivity. It does not recover the original input.

For a simple example, suppose a camera preserves one feature and reduces another to one thousandth of its original strength. The residual from the weak feature is 1,000 times smaller and the backward pass multiplies it by another factor of 0.001. With the same initial error, its contribution to an ordinary gradient step is a million times smaller. An inverse would instead amplify the weak measurement. If the measurement vanishes entirely, there is nothing left to amplify. This is an illustration of the principle, not a measured scale factor for the microscope.

### We know the original fit missed a better solution

I replayed the same noiseless synthetic chart with known phase, illumination and lens. I also moved the reconstructed amplitude toward the known amplitude by a chosen fraction and recomputed all 129 photos at every tested point. The zero-error endpoint and descent along this direction rule out an exact tie between this particular reconstruction and the truth.

| Move from the 1,000-step fit toward truth | Training camera error | Withheld camera error | False halo |
|---|---:|---:|---:|
| None | 9.97 × 10⁻⁷ | 1.09 × 10⁻⁶ | 53.5% |
| 1% | 9.78 × 10⁻⁷ | 1.07 × 10⁻⁶ | 52.9% |
| 50% | 2.57 × 10⁻⁷ | 2.78 × 10⁻⁷ | 25.3% |
| 100% | 0 | 0 | 0% |

Between 200 and 1,000 updates the original fit reduced training camera error by 80.6% and whole-image amplitude error by 6.7%. At the same time its fine-bar intensity error **rose 3.3%** and its false halo grew from 49.0% to 53.5%. Improvements in one place can outweigh deterioration elsewhere.

There is also a local explanation from the [earlier edge intervention](../imaged-synthetic/experiment1/README.md). When the dark side of an edge lets too much light through, the optimizer has reason to make the white pixels immediately beside it too dark. Those darkened pixels, in turn, make brightening a strip farther out useful for the fit. At 1,000 steps, the very first white row was at 11% of its correct brightness. Supplying the true opaque regions from the start reduced the false halo to 18.3%. That diagnostic gives away the edge locations. It does not establish that the same mechanism drives every halo.

### Some changes are invisible to the simulator

The 97 training images contain over two million readings, but the code produces them from at most 156,570 real intermediate values derived linearly from 331,776 free amplitudes. Even adding the other 32 views only raises that upper bound to 157,210. Different inputs can therefore give identical measurements. The [derivation and its limits](method.md) apply specifically to this numerical implementation with known phase.

![Matched-strength stripe perturbations and their camera responses](sensitivity.png)

As a separate numerical check, a four-pixel stripe pattern changed the raw camera signal about 3,358 times less than an equally strong 16-pixel pattern. The weaker response reached the scale of floating-point error. This illustrates poor sensitivity. Neither test says that the particular 53.5% halo is invisible.

## A small experiment with a learned inverse

I used 80 new simulated scenes to create pairs of original objects and camera images, then trained a convolutional neural network to predict each original amplitude image from all 97 camera images. The training scenes contained random disks, rectangles, partially transparent shapes and phase changes. Some edges had real bright rims. The network never trained on the chart or on its bar positions. It learned from the known original objects, an additional source of supervision beyond reproducing the pictures.

![Learned inverse outputs and iterative comparisons](comparison.png)

| Chart reconstruction | Image error | Fine-bar error | False halo | Withheld camera error |
|---|---:|---:|---:|---:|
| Original fit | 0.0640 | 0.462 | 53.5% | 1.09 × 10⁻⁶ |
| Network alone | 0.0701 | 0.384 | 25.3% | 6.73 × 10⁻⁵ |
| Network followed by original optimizer | 0.0557 | 0.515 | 20.6% | 2.03 × 10⁻⁶ |
| Smooth start followed by direct gradient descent | 0.0431 | 0.322 | **18.8%** | 1.47 × 10⁻⁸ |
| Network followed by direct gradient descent | **0.0375** | 0.323 | 24.7% | **4.27 × 10⁻⁹** |

All iterative chart fits use 1,000 updates. The network alone is a single pass. The true phase is supplied for optical replays and all iterative fits. Image and bar errors compare directly against the known truth, in amplitude and white-normalized intensity respectively. Lower is better. The different error columns have different units.

The clean comparison is between the last two rows because they share an optimizer. The learned start reduced whole-image error 12.9% and withheld camera error 70.9%. The false halo rose by 5.9 percentage points. Bar error changed by only 0.3%. The standalone network even missed the center bar of one fine triplet. Refinement recovered it. This is a case where a good-looking prior can remove real structure.

### Does it work on other scenes?

On eight independently generated scenes, I gave both starting images the same 200 direct gradient steps, keeping the lens and phase known. The network start lowered amplitude error on all eight, from 0.0453 to 0.0370 on average, an 18.4% reduction. The average training camera error also fell by 74.7%. These examples come from the same family as the 80 training images. They give useful evidence of generalization within this simulation, with no evidence yet of performance on a real camera with unknown phase.

### What would a learned backward step do?

The network I tested maps camera images to an initial estimate. A different experiment would train the **update itself**. Start with a guess, simulate the camera readings and compute the usual gradient. Give a small network the current guess, the gradient and the previous update. Its output is a correction to the guess. Repeat that loop a fixed number of times, training through the entire sequence using the known simulated object as the target. This is called algorithm unrolling. The direct learned inverse, conventional gradient updates and the combined method here give baselines for that comparison.

An important test would keep two versions of the same object, one with a real bright shoulder and the other plain. The model should remove the false rim and preserve the real one. Other pairs should add or delete a fine bar. A learned method that outputs a plausible default for both members cannot establish that the measurement resolved the difference.

[Methods and reproducibility](method.md) · [Numerical comparisons](evaluation.csv) · [Eight additional scenes](generalization.csv) · [Weights](inverse.pt) · [Complete archive](../imaged-inverse.zip)
