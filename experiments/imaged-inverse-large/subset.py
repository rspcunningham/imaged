"""Exploratory 2k comparison after first chart results. Use 10 new images per family, in seed order."""
import torch,numpy as np,csv
import build as bank
from train_large import train_one,stats,D
if __name__=='__main__':
    torch.set_num_threads(1)
    n=80
    bank.signals=bank.allocate((n,97,144,144))
    bank.targets=bank.allocate((n,576,576))
    with (D/'manifest.csv').open() as f:tab=list(csv.DictReader(f))
    for i in range(n):
        row=bank.sample(i)
        assert row[2]==tab[i]['sha256']
    s,x=torch.from_numpy(bank.signals),torch.from_numpy(bank.targets)
    av,sd=stats(s,bank.s_bg)
    train_one('subset_short',2000,s,x,bank.s_bg,av,sd)
