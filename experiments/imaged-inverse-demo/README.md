# Run the trained inverse

This is the frozen 2,048-scene model trained for 10,000 updates. It estimates amplitude from a stack of camera intensities. The example uses the original noiseless synthetic chart with the July illumination geometry. Real microscope performance has not been established.

From this directory in a Python environment with NumPy and PyTorch, run

```sh
python -m pip install -r requirements.txt
python reconstruct.py
```

This writes `output/amplitude.npy` and `output/intensity.npy` (amplitude squared), both 576 × 576. The last step loads the known chart and scores the prediction into `output/metrics.json`. Expected scores are 5.71% false halo, 21.86% reconstructed peak for the real 18% rim, 4/4 finest gaps and 0.25264 finest-bar intensity RMSE. The chart white level for display is 0.55². Displaying intensity relative to this level in the range 0 to 1.7 leaves room for overshoot.

## A different stack

```sh
python reconstruct.py my_stack.npy --out my_result
```

Or pass a directory with the individual files named exactly as in `split.json`. The loader reads only the `fit` list in its given order. An array must already have that order. A different order can produce convincing but incorrect results. No chart scoring runs on a custom input.

```python
from reconstruct import load_model, reconstruct
import numpy as np

model = load_model()
views = np.load("views.npy")
amplitude = reconstruct(views, model)
intensity = amplitude**2
```

The input shape is (97, 144, 144). Each plane is one registered single-LED exposure. The center view comes first. Ring 3 was excluded. Intensities must be floating point, finite and nonnegative, in the same units and with the same backgrounds as the simulation. The script applies the square-root transform and normalization internally. Do not normalize each view independently. An array alone does not identify its channel order, optical settings or radiometric scale. This is a fixed-geometry model. Substituting raw camera counts, arbitrary LEDs or a different magnification would require further validation.

The simulated gains are 1. The synthetic intensity offsets are 0.030 for rings 0–2, 0.004 for ring 4, 0.002 for ring 5, and 0.0013 for ring 6. The network knows the center offset and has per-channel normalization statistics stored in the checkpoint. The model returns amplitude only. No phase information, target image, iterative solver or withheld camera views are supplied to the forward pass.

## Scope of the check

The demo contains only the 97 input images. It computes the object-space metrics from the original synthetic chart. The optional 1,000-step optimization and the withheld 32-camera check in the full study use the simulator and true object phase, and are separate from the direct inference illustrated here. The reference chart was excluded from supervised training, though the research question and design of the scene families were informed by earlier work on the same chart.

The halo score compares the average peak intensity across 12 plain edges to reconstructed white. There are 8 genuine rim edges. The finest patterns are group 9.3 in both directions. A gap counts when its central region is brighter than the adjacent two bars. The pixel metric averages the intensity RMSE for the two boxes, using true white as 1. These are calculated independently in `score_chart.py`.
