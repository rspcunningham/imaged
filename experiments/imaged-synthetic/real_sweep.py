"""Exploratory constrained real-data sweep, using the original July fold-0 state."""
from pathlib import Path
import json,argparse,time
import numpy as np
HERE=Path(__file__).resolve().parent
SRC=HERE/'real_input'
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
WHITE=np.s_[648:832,416:596]
LABELS=['zero','planted','early','late']
def trajectory(cfg):
    import torch
    from run import CUT,KX,KY,project,mse,PtychographyModel,FPMForwardModel
    m=json.loads((SRC/'meta.json').read_text())
    split=json.loads((HERE/'split.json').read_text())
    assert all(m[n]==split[n] for n in ['fit','withhold'])
    obs=torch.from_numpy(np.load(SRC/'observed.npy')[:97])[None]
    assert obs.shape==(1,97,224,224)
    model=PtychographyModel(obs,KX[:97],KY[:97],object_to_capture_ratio=4,pupil_cutoff_cyc_per_px_init=CUT,
                            pupil_phase_radial_order=3,pupil_amplitude_radial_order=0)
    fw=FPMForwardModel(model.window,KX[97:]/4,KY[97:]/4)
    model.load_state_dict(torch.load(SRC/'model.pt',map_location='cpu',weights_only=True))
    with torch.no_grad():
        z=model.object()[0]
        w=z[WHITE].abs().square().mean()
        orig=torch.stack([z[y:y+14,x0:x1].abs().square().mean(1) for x0,x1,y in EDGES])
        peaks=orig.max(1).values/w-1
        peak=float(peaks.mean())
        obs_mse=float(mse(model(slice(None)),obs))
        orig_row=np.genfromtxt(HERE/'tables'/'real_folds.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
        q=orig_row[orig_row['fold']==0]
        early=float(q[q['step']==200]['overshoot'][0])
        assert abs(obs_mse/q[q['step']==1000]['objective'][0]-1)<1.e-5
        assert abs(peak-q[q['step']==1000]['overshoot'][0])<1.e-5
    amounts=dict(zip(LABELS,[0.,.18,early,peak]))
    if cfg.mode=='fixed':
        for mod in [model.pupil,model.backgrounds,model.illumination_gains]:mod.requires_grad_(False)
    dest=cfg.cache/(cfg.mode+'_'+cfg.direction)
    dest.mkdir(exist_ok=True,parents=True)
    print(cfg.mode,cfg.direction,obs_mse,peak,flush=True)
    @torch.no_grad()
    def constrain(target):
        raw=model.object.raw_amplitude[0]
        v=raw[WHITE]
        v.copy_(torch.logit((torch.sigmoid(v)*torch.sqrt(w/torch.sigmoid(v).square().mean())).clamp(1e-7,1.-1e-7)))
        for k,(x0,x1,y) in enumerate(EDGES):
            patch=raw[y:y+14,x0:x1]
            r=torch.sigmoid(patch)**2
            desired=target[k,:,None]
            for _ in range(6):
                r=(r*(desired/r.mean(1,keepdim=True))).clamp(1.e-14,1.-3.e-7)
            patch.copy_(torch.logit(torch.sqrt(r)))
    start=time.monotonic()
    order=LABELS if cfg.direction=='up' else LABELS[::-1]
    lines=[]
    for label in order:
        value=amounts[label]
        target=torch.minimum(orig,w)+torch.relu(orig-w)*(value/peak)
        constrain(target)
        opt=torch.optim.AdamW([dict(name=k,params=[p for p in getattr(model,k).parameters() if p.requires_grad],lr=lr)
            for k,lr in [('object',.016),('pupil',.001),('illumination_gains',.003),('backgrounds',.003)]],weight_decay=0.)
        for t in range(cfg.budget+1):
            for g in opt.param_groups:
                if t==0:g['rate']=g['lr']
                g['lr']=g['rate']*(.05+.95*np.cos(.5*np.pi*t/cfg.budget)**2)
            opt.zero_grad(set_to_none=True)
            loss=mse(model(slice(None)),obs)
            loss.backward()
            grad=float(model.object.raw_amplitude.grad.norm()+model.object.phase.grad.norm())
            lines.append((label,t,float(loss.detach()),grad))
            if t in [0,cfg.budget//2,cfg.budget]:
                with torch.no_grad():
                    z=model.object()
                    pu=model.pupil()
                    raw=project(fw,z,pu)[0]
                    intensity=z[0].abs()**2
                    ref=intensity[WHITE].mean()
                    achieved=torch.stack([intensity[y:y+14,x0:x1].mean(1) for x0,x1,y in EDGES])
                    trough=torch.stack([1-intensity[y+12:y+25,x0:x1].mean(1).min()/ref for x0,x1,y in EDGES])
                    primal=float(torch.max(abs(achieved-target))/w)
                    assert primal<2e-5 and abs(float(ref/w)-1)<1e-4,(primal,float(ref/w))
                    np.savez(dest/f'{label}_{t}.npz',target=value,peak=float((achieved.max(1).values/ref-1).mean()),
                      trough=float(trough.mean()),white=float(ref),primal=primal,grad=grad,train=float(loss),raw=raw.numpy(),
                      rows=achieved.numpy(),gains=model.illumination_gains().numpy(),offsets=model.backgrounds.incoherent_intensity().numpy())
                    if t==cfg.budget:
                        np.savez(dest/f'field_{label}.npz',object=z[0].numpy(),pupil=pu[0].numpy())
                    print(label,t,float(loss)*1e3,grad,primal,round(time.monotonic()-start,1),flush=True)
            if t==cfg.budget:break
            opt.step()
            constrain(target)
        with open(HERE/'tables'/f'real_{dest.name}_trace.csv','w') as f:
            f.write('target_label,update,train,raw_object_gradient_norm\n')
            for x in lines:f.write(','.join(map(str,x))+'\n')
    (dest/'done').touch()
def score(cfg):
    import pandas as pd
    from scipy.ndimage import maximum_filter
    from score import calibrate,amplitude
    m=json.loads((SRC/'meta.json').read_text())
    y=np.load(SRC/'observed.npy')[97:].astype(float)*(m['train_scale']/m['center_scale'])
    regions=[np.s_[y0//4-5:y0//4+10,x0//4-3:(x1+3)//4+3] for x0,x1,y0 in EDGES]
    mask=np.zeros((224,224),bool)
    for r in regions:mask[r]=True
    support=~maximum_filter(mask,size=25,mode='constant',cval=True)
    support[::2,:]=False
    support[:,::2]=False
    assert not (support&mask).any()
    rows=[]
    for path in sorted(cfg.cache.glob('*_*/*_[0-9]*.npz')):
        mode,direction=path.parent.name.split('_')
        label,t=path.stem.split('_')
        d=dict(np.load(path))
        for j,(n,p,yy) in enumerate(zip(m['withhold'],d['raw'],y,strict=True)):
            p=p.astype(float).clip(min=0)
            g,b=calibrate(p[support],yy[support],True)
            err=(amplitude(g*p+b)-amplitude(yy))**2
            rows.append(dict(mode=mode,direction=direction,label=label,t=int(t),name=n,ring=int(n[4:6]),
                local=np.mean([err[q].mean() for q in regions]),full=err.mean(),**{k:float(d[k]) for k in ('train','target','peak','primal','grad','trough','white')}))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'tables'/'real_sweep_led.csv',index=False)
    s=df.groupby(['mode','direction','t','label']).mean(numeric_only=True).drop(columns='ring').reset_index().sort_values(['mode','direction','t','target'])
    s.to_csv(HERE/'tables'/'real_sweep.csv',index=False)
    print(s[s.t.isin([0,cfg.budget])].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=HERE/'sweep')
    p.add_argument('--mode',choices=['fixed','joint'],default='fixed')
    p.add_argument('--direction',choices=['up','down'],default='up')
    p.add_argument('--budget',type=int,default=64)
    p.add_argument('--score',action='store_true')
    cfg=p.parse_args()
    (score if cfg.score else trajectory)(cfg)
