# Continue on an Apple silicon Mac

**[Start here for the latest cloud and Mac handoff](CONTINUE.md)** · [Mac report](mac-report/attention-range.html) · [Pooling results](imaged-probe/RESULTS.md)

This guide covers the initial setup at 0b55d50. The [subsequent Mac report](mac-report/attention-range.html) documents global training and the five-model comparison. Inspect existing local runs before starting training.

## Set up

Use a native arm64 terminal on the M3, with Git and [uv](https://docs.astral.sh/uv/) available. From an existing checkout, save any local changes before switching branches.

```sh
git fetch origin experimental
git switch experimental
git pull --ff-only origin experimental
uv sync --frozen
uv pip install scipy pandas
.venv/bin/python -c "import platform, torch; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())"
open experiments/Attention-viewer.html
.venv/bin/python experiments/imaged-window/global_rope.py
```

The last command prints the trainable count. The viewer works offline. The environment check should show arm64 and True for MPS. If a different package manager is preferred, install the requirements in imaged-window alongside the repo's Python 3.13 dependencies. The viewer and figures require no Python.

## Inspect the current pixel transformer

The C++ sliding kernel is a Linux CPU optimization. Skip the Linux build on Apple silicon. The reference path uses ordinary PyTorch. Run from the repository root.

```sh
cd experiments/imaged-window
NATIVE_TORCH=1 ../../.venv/bin/python - <<'PY'
import numpy as np
import torch
from network import load
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
net = load('pixel').to(device)
images = torch.from_numpy(np.load('../imaged-inverse-demo/views.npy'))[None].to(device)
prediction = net.predict(images).cpu().numpy()[0]
print(device, prediction.shape, 'max difference from CPU', np.abs(prediction - np.load('pixel/syn.npy')).max())
PY
cd ../..
```

This compares a frozen synthetic prediction with the archived result. A different backend can give different floating-point rounding. Do not use the Linux replay script directly on macOS. It compiles x86 code and the training bank uses Linux fork behavior.

## Original global run

Run this **only to start a new training job**, from the repository root.

```sh
.venv/bin/python -u experiments/imaged-window/train_global.py
```

The runner chooses Apple MPS if available and otherwise prints CPU. It generates the synthetic training bank with the CPU simulator, writes roughly 9.6 GB of half-precision signals and targets to the ignored results/global-rope directory and sends ten crops per update to the selected device. Allow extra space for the environment, checkpoints and temporary tensors. It reuses the existing normalization and sampling seed. Rerunning resumes at the latest 500-update checkpoint. Keep the bank and its progress marker together. For a fresh run choose a fresh output directory. On Mac the MPS training path and memory requirements are unverified. If an MPS operator is unsupported, the PyTorch environment variable PYTORCH_ENABLE_MPS_FALLBACK=1 can let some operations run on CPU. It does not fix a memory shortage.

The old 97-wide transformer has 198,528 weights including 784 relative position biases. GlobalPixel keeps its two blocks, eight heads, 104 internal attention channels, 97 residual channels and fourfold output scale. It rotates three coordinate pairs for x and three for y per head, leaving one component alone. Attention uses all pixels in its input. The angles are fixed and each head shares the same coordinate frequencies. There are no learned position tables and no CNN initialization.

The training crop contains 784 tokens. A full July pass contains 129,600. Even within one layer and one head this means about 16.8 billion score entries. The implementation can split queries while retaining every key and value. That bounds temporary memory without changing which pixels can interact. It does not reduce the quadratic work. A full-image global evaluation cannot use the cropped shortcut in infer.py. The wider range of distances and many more competing keys at test time are additional experimental changes.

Recommended order for a continuing session

1. Check MPS availability, the saved local reference and a small forward and backward pass for global attention. No M3 measurement has yet been obtained.
2. Match the existing synthetic scene generator, input order, 100,000 draws and objective. Compare with a **local 2D RoPE control** before attributing a change to global access. This separates positional encoding from attention range.
3. Freeze the weights. Score the full synthetic field, including plain and deliberately bright edges, both group 9.3 triplets and middle-stripe deletion. Check memory and inference feasibility before requesting a full July pass. Avoid presenting tiled crops as full attention.
4. For global attention, test translation using a controlled common field. A circular shift makes opposite edges adjacent by wrapping the values while their rotary coordinates stay on a finite grid. Report any boundary effect separately. Keep the smallest-bar accuracy and origin sensitivity separate.
5. Consider depth at fixed token width, with matched crop context, then width at fixed depth. A separate hypothesis is attention over LED identities within each pixel. The current code only attends across spatial locations.
