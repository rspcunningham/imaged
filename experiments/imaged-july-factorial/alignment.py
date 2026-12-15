"""200-update decomposition of A on the point-source, independent-gain branch."""
from solve import *
import solve
CASES=['tilt','curve','seed','zero']
def run(k,mode):
    assert mode in CASES
    dst=D/'separation'
    target=dst/f'fits/fold{k}/{mode}/0200.npz'
    if target.exists() and '--force' not in sys.argv:return
    fit=Fit(k,'B' if mode=='seed' else 'A')
    fit.label=mode
    if mode=='seed':
        init=inputs(k)[-1]
        u=(torch.arange(G,dtype=torch.float32)-(G-1)/2)/G
        y,x=torch.meshgrid(u,u,indexing='ij')
        q=.5*(x*x+y*y)
        basis=torch.stack([x,y,q-q.mean()]).reshape(3,-1)
        shift=torch.tensor([init[t] for t in ['dx','dy','curve']])
        with torch.no_grad():fit.obj.phase.copy_(((2*torch.pi*shift)@basis).reshape(1,G,G))
    elif mode=='zero':
        with torch.no_grad():fit.shift.zero_()
    else:
        drop=[2] if mode=='tilt' else [0,1]
        with torch.no_grad():
            fit.b[drop]=0
            fit.norm[drop]=1
            fit.shift[drop]=0
    try:
        solve.D=dst
        fit.run(200)
    finally:solve.D=D
    with torch.no_grad():
        values=fit.values()
        z,p,g,b,sh=values
        exact=float(loss(fit.y,render(z,p,sh,32),g,b))
        diff=abs(exact/np.load(target)['train_loss'].item()-1.)
        assert diff<1e-5
        target.with_suffix('.check').write_text(json.dumps({'loss':exact,'relative_difference':diff}))
if __name__=='__main__':
    for k in range(4):
        for mode in CASES:run(k,mode)
