"""Frozen learned inverse. CPU inference from a fixed, ordered stack of 97 views."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


class Inverse(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, 97, 1, 1))
        self.register_buffer("scale", torch.ones(1, 97, 1, 1))
        self.register_buffer("center_bg", torch.tensor(0.0))
        layers = [nn.Conv2d(97, 48, 1), nn.SiLU()]
        for _ in range(5):
            layers.extend([nn.Conv2d(48, 48, 3, padding=1), nn.SiLU()])
        layers.extend([nn.Conv2d(48, 16, 3, padding=1), nn.PixelShuffle(4)])
        self.net = nn.Sequential(*layers)

    def forward(self, views):
        # Match the exact transform, padding, skip connection and clipping of the study.
        s = F.pad((views + 0.01).sqrt(), (6, 6, 6, 6), mode="circular")
        center = (s[:, :1].square() - 0.01 - self.center_bg).clamp_min(0).sqrt()
        base = F.interpolate(center, scale_factor=4, mode="nearest")
        residual = self.net((s - self.mu) / self.scale)
        amplitude = base + 0.12 * residual
        return amplitude[:, 0, 24:-24, 24:-24].clamp(0, 1).contiguous()


def load_model():
    model = Inverse()
    weights = torch.load(HERE / "large_long_10000.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.eval()


@torch.inference_mode()
def reconstruct(views, model=None):
    """Map float intensities in split.json fit order to a 576 x 576 amplitude."""
    v = np.asarray(views)
    if v.shape != (97, 144, 144):
        raise ValueError(f"Expected 97 ordered 144 x 144 views, got {v.shape}")
    if not np.issubdtype(v.dtype, np.floating):
        raise ValueError("Use float intensities in the simulator's units.")
    v = np.array(v, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(v).all() or v.min() < 0:
        raise ValueError("Inputs must be finite, nonnegative intensities.")
    if model is None:
        model = load_model()
    return model(torch.from_numpy(v)[None])[0].numpy()


def read_views(path):
    if path.is_dir():
        names = json.loads((HERE / "split.json").read_text())["fit"]
        return np.stack([np.load(path / name, allow_pickle=False) for name in names])
    return np.load(path, allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", type=Path, help="Ordered .npy stack or directory with named views")
    p.add_argument("--out", type=Path, default=Path("output"))
    args = p.parse_args()
    torch.set_num_threads(1)
    a = reconstruct(read_views(args.input or HERE / "views.npy"))
    args.out.mkdir(exist_ok=True, parents=True)
    np.save(args.out / "amplitude.npy", a)
    np.save(args.out / "intensity.npy", a**2)
    print(f"Wrote {a.shape} amplitude and intensity arrays in {args.out}")
    if args.input is None:
        # The simulator, phase, chart labels and withheld frames play no part in inference.
        from score_chart import score
        metrics = score(a)
        print(json.dumps(metrics, indent=2))
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
