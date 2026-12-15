"""One matched 10k run on the Mac. All new outputs stay in the ignored results folder."""
import csv
from pathlib import Path
import os

import numpy as np
import torch

from global_rope import GlobalPixel
from diversity import generate
from render import offset, render

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1] / "results" / 'global-rope'
SEED = 1846
STEPS = 10000
COUNT = 2048
BG = (offset[:97] + .01).sqrt()


@torch.no_grad()
def bank():
    # Use disk-backed arrays so MPS and training data do not compete for unified memory.
    def mapped(name, dims):
        path = DEST / name
        return np.memmap(path, dtype=np.float16, mode='r+' if path.exists() else 'w+', shape=dims)

    signals = mapped('signal.f16', (COUNT, 97, 144, 144))
    targets = mapped('target.f16', (COUNT, 576, 576))
    marker = DEST / 'bank.progress'
    start = int(marker.read_text()) if marker.exists() else 0
    for i in range(start, COUNT):
        a, phase = generate(i)
        u = torch.from_numpy(a)
        z = torch.exp(1j * torch.from_numpy(phase))
        signals[i] = ((render(u, z) + .01).sqrt() - BG).half().numpy()
        targets[i] = a
        if (i + 1) % 64 == 0:
            signals.flush()
            targets.flush()
            marker.write_text(str(i + 1))
            print('Prepared scenes', i + 1, flush=True)
    return torch.from_numpy(signals), torch.from_numpy(targets)


def train():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('Training on', device, flush=True)
    DEST.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = GlobalPixel()
    ref = torch.load(HERE / 'base/weights.pt', weights_only=True, map_location='cpu')
    for name in ['mu', 'scale', 'center_bg']:
        getattr(net, name).copy_(ref[name])
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0018, weight_decay=.0001, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00012)
    resume = DEST / 'resume.pt'
    log = DEST / 'training.csv'
    start = 0
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location='cpu')
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['opt'])
        schedule.load_state_dict(state['lr'])
        start = state['step']
        rng.bit_generator.state = state['rng']
        log.write_text(''.join(log.read_text().splitlines(True)[:start // 100 + 1]))
    else:
        log.write_text('step,loss_rmse\n')
    if start < STEPS:
        signals, targets = bank()
    bucket = []
    for step in range(start + 1, STEPS + 1):
        source, truth = [], []
        for _ in range(10):
            i = rng.integers(COUNT)
            y, x = rng.integers(117, size=2)
            source.append(signals[i, :, y:y+28, x:x+28])
            truth.append(targets[i, 4*y+24:4*y+88, 4*x+24:4*x+88])
        signal = (torch.stack(source).float() + BG).to(device)
        target = torch.stack(truth).float().to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = (net(signal)[:, 24:-24, 24:-24] - target).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .15)
        optimizer.step()
        schedule.step()
        bucket.append(loss.detach())
        if step % 100 == 0:
            rmse = torch.stack(bucket).mean().sqrt().item()
            assert np.isfinite(rmse)
            with log.open('a') as stream:
                csv.writer(stream).writerow((step, rmse))
            print(step, rmse, flush=True)
            bucket.clear()
        if step % 500 == 0:
            tmp = resume.with_suffix('.tmp')
            torch.save(dict(step=step, model=net.state_dict(), opt=optimizer.state_dict(),
                            lr=schedule.state_dict(), rng=rng.bit_generator.state), tmp)
            os.replace(tmp, resume)
    torch.save(net.cpu().state_dict(), DEST / 'weights.pt')


if __name__ == '__main__':
    train()
