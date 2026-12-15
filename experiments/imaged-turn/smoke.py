from base import *
import fit_turn as ft
from pairs import setup_pair
from diskpairs import draw
from evaluate import turn
from tempfile import TemporaryDirectory
import torch
ft.STEPS=2
def run():
    torch.set_num_threads(1)
    q=np.random.default_rng(882015).uniform(-np.pi,np.pi,size=4)
    x=np.empty((2,4,97,18,18),'f')
    k=np.empty((2,4,2,97,2),'f')
    t=np.empty((2,4,2,24,24),'f')
    for mode in (0,1):
        for i in range(4):
            a,b,c=turn(setup_pair(i),np.rad2deg(q[i]) if mode else 0)
            x[mode,i]=np.sqrt(a[:,:18,:18]+.01); k[mode,i]=b;t[mode,i]=c[:,:24,:24]
    data=x[0,:,None].repeat(16,axis=1)
    tar=t[0,:,0,None].repeat(16,axis=1)
    order=np.tile(np.arange(4),(2,2,1))
    with TemporaryDirectory() as d:
        ft.OUT=Path(d)
        def tempwrite(name,rows):
            with (Path(d)/(name+'.csv')).open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        ft.write=tempwrite
        ft.train(data,k[0,:,0],tar,order,x,k,t)
if __name__=='__main__':run()
