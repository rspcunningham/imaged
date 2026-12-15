"""Exploratory spatial breakdown for the 64 independent test scenes."""
from bench import *
@torch.no_grad()
def split():
    nets={n:load(n) for n in FITS}
    rows=[]
    for i in range(64):
        idx=i+30000
        a,p=generate(idx)
        x=torch.from_numpy(a)
        s=(render(x,torch.exp(1j*torch.from_numpy(p)))+.01).sqrt()
        for name,net in nets.items():
            err=(invert(net,s)-x).square()
            inside=err[24:-24,24:-24]
            border=(err.sum()-inside.sum())/(err.numel()-inside.numel())
            rows.append(dict(index=idx,family=FAMILIES[i%8],method=name,rmse=float(err.mean().sqrt()),interior=float(inside.mean().sqrt()),border=float(border.sqrt())))
    table('independent_regions',rows)
if __name__=='__main__':split()
