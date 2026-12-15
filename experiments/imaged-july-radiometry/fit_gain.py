"""Fit new July fields, constraining the geometric mean gain in each dark ring relative to bright-field."""
from model import *
from fit import metrics
import argparse
D=Path(__file__).resolve().parent
def solve(k,arm,steps=1000):
    path=D/'fits'/arm/f'fold{k}'
    path.mkdir(exist_ok=True,parents=True)
    meta=json.loads((ROOT/'inputs'/f'fold{k}'/'meta.json').read_text())
    names=meta['fit']
    assert all(f[4:6]!='03' for f in names+meta['withhold'])
    ring=np.array([int(f[4:6]) for f in names])
    anchor=json.loads((D/'inputs'/f'{arm}.json').read_text())[str(k)]
    m,opt,observed,kx,ky=prepare(k,'SN')
    p=m.illumination_gains.log_gains
    groups=[torch.tensor(np.where(ring==j)[0]) for j in [4,5,6]]
    logratio=torch.tensor([np.log(anchor[str(j)]) for j in [4,5,6]],dtype=p.dtype)
    hard='relative' in anchor
    if hard:
        template=torch.log(torch.tensor(anchor['relative'],dtype=p.dtype))
        template-=template.mean()
    def constrain():
        with torch.no_grad():
            # Euclidean projection in log-gain space. Preserve the common scale and within-ring differences.
            avg=p.mean()
            if hard:
                p.copy_(avg+template)
                return
            b=p[:16].mean()
            for t,ix in zip(logratio,groups):
                p[ix]+=b+t-p[ix].mean()
            p.add_(avg-p.mean())
    constrain()
    eng=Engine(m.forward_model,observed[None,:97])
    st=time.monotonic()
    with (path/'trace.csv').open('w',buffering=1) as fp:
        for step in range(steps+1):
            opt.zero_grad(set_to_none=True)
            vals=fields(m,False)
            ell,grad=eng(vals)
            assert np.isfinite(ell)
            if step<steps:torch.autograd.backward(vals,grad)
            z,pu,g,b=map(array,vals)
            if step%5==0 or step==steps:
                report=dict(fold=k,arm=arm,step=step,elapsed=time.monotonic()-st,loss=ell,**metrics(z[0],g),radius=float(m.pupil.pupil_cutoff_cyc_per_px.detach()[0])*896)
                for j in (4,5,6):
                    value=np.exp(np.log(g[ring==j]).mean()-np.log(g[:16]).mean())
                    assert abs(value/anchor[str(j)]-1)<1.e-5
                    report[f'gm{j}']=value
                    report[f'avg{j}']=np.mean(g[ring==j])/np.mean(g[:16])
                    report[f'sdlog{j}']=np.std(np.log(g[ring==j]))
                if step==0:
                    w=csv.DictWriter(fp,fieldnames=list(report));w.writeheader()
                w.writerow(report)
                if step in (0,5,20) or step%100==0:
                    print(k,arm,step,'loss %.7g halo %.2f%% elapsed %.1fs'%(ell,100*report['halo'],report['elapsed']),flush=True)
            if step in [200,500,1000] or step==steps:
                tmp=path/'pending.npz'
                np.savez(tmp,object=z[0],pupil=pu[0],gains=g,offsets=b,cutoff=array(m.pupil.pupil_cutoff_cyc_per_px),train_loss=ell)
                tmp.replace(path/f'{step:04d}.npz')
            if step<steps:
                opt.step()
                constrain()
    (path/'done').touch()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm');ap.add_argument('fold',type=int);ap.add_argument('--steps',type=int,default=1000)
    a=ap.parse_args()
    solve(a.fold,a.arm,a.steps)
