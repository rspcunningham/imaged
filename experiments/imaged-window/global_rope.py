"""Global attention over pixels with fixed 2D rotary encoding, separate from fitted models.

Use a 28 x 28 crop in training. At full-field inference chunk only the queries.
All keys and values participate in every query. No padding, crop averaging or local masks.
"""
import torch
from torch import nn
from torch.nn import functional as F


def positions(height, width, device):
    rows, cols = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack((cols, rows), dim=-1).reshape(-1, 2, 1)
    freq = 10000.0 ** (-torch.arange(3, device=device, dtype=torch.float32) / 3)
    angles = (coords * freq).flatten(1)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    # Three pairs for x, three for y. Component 13 passes through untouched.
    a, b = x[..., :12].unflatten(-1, (6, 2)).unbind(-1)
    pairs = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return torch.cat((pairs.flatten(-2), x[..., 12:]), dim=-1)


class GlobalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(97)
        self.qkv = nn.Linear(97, 3 * 104)
        self.out = nn.Linear(104, 97)
        self.norm2 = nn.LayerNorm(97)
        self.mlp = nn.Sequential(nn.Linear(97, 291), nn.GELU(), nn.Linear(291, 97))

    def forward(self, x, pos, query_chunk):
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(batch, length, 3, 8, 13).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rotate(q, *pos), rotate(k, *pos)
        if query_chunk is None:
            z = F.scaled_dot_product_attention(q, k, v)
        else:
            z = torch.cat([F.scaled_dot_product_attention(t, k, v)
                           for t in q.split(query_chunk, dim=2)], dim=2)
        x = x + self.out(z.transpose(1, 2).reshape(batch, length, 104))
        return x + self.mlp(self.norm2(x))


class GlobalPixel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, 97, 1, 1))
        self.register_buffer("scale", torch.ones(1, 97, 1, 1))
        self.register_buffer("center_bg", torch.tensor(0.03))
        self.blocks = nn.ModuleList([GlobalBlock(), GlobalBlock()])
        self.head = nn.Sequential(nn.LayerNorm(97), nn.Linear(97, 16))

    def forward(self, signal, query_chunk=None):
        # Training input uses the same square-root intensities as network.py.
        batch, channels, h, w = signal.shape
        assert channels == 97
        base = (signal[:, 0].square() - 0.01 - self.center_bg).clamp_min(0).sqrt()
        x = ((signal - self.mu) / self.scale).flatten(2).transpose(1, 2)
        pos = positions(h, w, x.device)
        for block in self.blocks:
            x = block(x, pos, query_chunk)
        residual = self.head(x).transpose(1, 2).reshape(batch, 16, h, w)
        return F.interpolate(base[:, None], scale_factor=4, mode="nearest")[:, 0] + 0.12 * F.pixel_shuffle(residual, 4)[:, 0]

    @torch.inference_mode()
    def predict(self, views, query_chunk=64):
        return self((views.clamp_min(0) + 0.01).sqrt(), query_chunk).clamp(0, 1)


if __name__ == "__main__":
    model = GlobalPixel()
    count = sum(p.numel() for p in model.parameters())
    assert count == 197744
    print(f"Global pixel transformer with fixed 2D RoPE, {count:,} trainable parameters")
