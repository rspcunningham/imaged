"""Fit each July condition using full-batch Adam and paired training-only scaling."""
from model import *
import argparse
W=np.s_[648:832,416:596]
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
def metrics(z,g):
    w=(abs(z[W]).astype(float)**2).mean()
    q=np.stack([(abs(z[y:y+25,x0:x1]).astype(float)**2).mean(1) for x0,x1,y in EDGES])
    p=q[:,:14].max(1)
    return dict(white=w,halo=p.mean()/w-1,trough=1-q[:,12:25].min(1).mean()/w,peak=p.mean(),
        edge0=p[0]/w-1,edge1=p[1]/w-1,edge2=p[2]/w-1,ratio6=g[-36:].mean()/g[:16].mean())
def run(k,condition,engine='fast',steps=1000,root=ROOT/'results'):
    original=condition=='replay'
    tag='SN' if original else condition
    assert tag in ('SN','SS','DN','DS') and condition!='SN'
    direct=tag[0]=='D'
    m,opt,y,kx,ky=prepare(k,tag)
    p=root/f'fold{k}'/condition
    p.mkdir(parents=True,exist_ok=True)
    tr=y[None,:97]
    if engine=='fast':eng=Engine(m.forward_model,tr)
    st=time.monotonic()
    with (p/'trace.csv').open('w',buffering=1) as f:
        for i in range(steps+1):
            opt.zero_grad(set_to_none=True)
            vals=fields(m,direct)
            if engine=='fast':
                ell,grad=eng(vals)
                if i<steps:torch.autograd.backward(vals,grad)
            else:
                val=exact(m.forward_model,vals,tr)
                ell=float(val.detach())
                if i<steps:val.backward()
            assert np.isfinite(ell)
            obj,pu,g,b=map(array,vals)
            q=dict(fold=k,tag=condition,step=i,loss=ell,**metrics(obj[0],g),
                na=float(m.pupil.pupil_cutoff_cyc_per_px.detach()[0])*.525*4*2.7/1.12)
            if i==0:
                w=csv.DictWriter(f,fieldnames=list(q));w.writeheader()
            w.writerow(q)
            if i in STEPS or i==steps:
                file=p/f'{i:04}.npz'
                tmp=p/'pending.npz'
                np.savez(tmp,object=obj[0],pupil=pu[0],gains=g,offsets=b,cutoff=array(m.pupil.pupil_cutoff_cyc_per_px),train_loss=ell)
                tmp.replace(file)
                if original and i in STEPS:
                    ref=np.load(ROOT/'results'/f'fold{k}'/'SN'/file.name)
                    err=np.linalg.norm(ref['object']-obj[0])/np.linalg.norm(ref['object'])
                    print('replay check',i,'relative field error',float(err),'peak delta pp',100*(q['halo']-metrics(ref['object'],g)['halo']),flush=True)
            if i in [0,1,5,10,25,50,75] or i%100==0:
                print(k,condition,i,'halo %.3f loss %.7f gain6 %.3f elapsed %.2f'%(q['halo'],ell,q['ratio6'],time.monotonic()-st),flush=True)
            if i==steps:break
            opt.step()
            if direct:
                with torch.no_grad():m.object.raw_amplitude.clamp_(0,1)
    (p/'done').touch()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cases',nargs='+',help="fold number followed by two-letter arm or replay")
    ap.add_argument('--engine',choices=['torch','fast'],default='fast')
    ap.add_argument('--root',type=Path,default=ROOT/'results')
    ap.add_argument('--steps',type=int,default=1000)
    args=ap.parse_args()
    for key in args.cases:run(int(key[0]),key[1:],args.engine,args.steps,args.root)
