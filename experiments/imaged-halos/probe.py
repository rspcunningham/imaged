"""Look for evidence of bar detail in independent LED intensities using local edits."""
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.fft import fft,fft2,ifft2
from measure import parse,unarchive,get_obj,source_for,TEMPLATE,score_local
from score import amplitude
N=896

def prepare(obj,box,k):
    r=box['rect']
    y=np.arange(4*(r['y0']-248),4*(r['y1']-248))
    x=np.arange(4*(r['x0']-400),4*(r['x1']-400))
    s=np.s_[y[0]:y[-1]+1,x[0]:x[-1]+1]
    q=np.s_[y[0]//4:(y[-1]+1)//4,x[0]//4:(x[-1]+1)//4]
    base=obj[s]
    w=(np.hanning(len(y))[:,None]*np.hanning(len(x))[None,:]).ravel()
    edits={}
    for axis,idx in [('X',x[None,:]),('Y',y[:,None])]:
        freq=2**(9+(box['element']-1)/6)
        phi=np.broadcast_to(idx,base.shape).ravel()*2*np.pi*freq*1.12e-3/(2.7*4)
        X=np.column_stack([np.ones(len(w)),np.sin(phi),np.cos(phi)])
        coef=np.linalg.solve(X.T@(w[:,None]*X),X.T@(w*base.ravel()))
        wave=X[:,1:]@coef[1:]
        signal=(w*(wave-np.average(wave,weights=w))).reshape(base.shape)
        for key,factor in ([('weaken',-1.),('boost',.5)] if axis==box['orientation'] else [('orthogonal',-1.)]):
            edit=base+factor*signal
            edits[key]=edit/np.maximum(1,abs(edit))-base
    fy=np.exp(-2j*np.pi/N*np.outer(k,y))
    fx=np.exp(-2j*np.pi/N*np.outer(k,x))
    return s,q,x,y,fy,fx,edits

def intensity(z):
    return (np.abs(z)**2).reshape(z.shape[0]//4,4,z.shape[1]//4,4).mean(axis=(1,3))

def analyze(z,f,method,a):
    root=source_for(method,a)
    pred=np.load(root/f'fold{f}'/(method+'_pred.npy')).astype(float).clip(min=0.)
    meta=json.loads(z.read(f'fold{f}/meta.json'))
    obs=unarchive(z,f,'observed.npy')[97:].astype(float)*(meta['train_scale']/meta['center_scale'])
    kxy=unarchive(z,f,'kxy.npy')[:,97:].astype(float)/4
    p=get_obj(z,f,method,root)
    obj=p['object'].astype(complex)
    pupil=p['pupil'].astype(complex)
    h=pupil.shape[0]//2
    k=np.r_[0:h,-h:0]
    rois=[b for b in TEMPLATE['bar_rois'] if b['group']==9]
    edits=[prepare(obj,b,k) for b in rois]
    data=[]
    for i,name in enumerate(meta['withhold']):
        ring=int(name[4:6])
        if ring<4:continue
        u=score_local(pred[i],obs[i])
        gain,offset=u['gain'],u['offset']
        ex,ey=np.exp(2j*np.pi*kxy[:,i,None]*np.arange(N))
        # Only the pupil window and the six query rectangles are needed.
        spec=fft(fft(obj*ey[:,None]*ex[None,:],axis=1)[:,k],axis=0)[k,:]*pupil
        for box,(s,q,x,y,fy,fx,deltas) in zip(rois,edits,strict=True):
            base=fy.conj().T@spec@fx.conj()/N**2
            target=amplitude(obs[i][q])
            orig=intensity(base)
            check=np.linalg.norm(orig-pred[i][q])/np.linalg.norm(orig)
            assert check<1e-4
            original=amplitude(gain*orig+offset)
            row=dict(fold=f,filename=name,method=method,ring=ring,element=box['element'],orientation=box['orientation'],
                     before=((original-target)**2).mean(),relative_check=check)
            for key,delta in deltas.items():
                patch=delta*ey[y,None]*ex[None,x]
                change=(fy@patch@fx.T)*pupil
                edited=intensity(base+fy.conj().T@change@fx.conj()/N**2)
                after=amplitude(gain*edited+offset)
                row[key]=((after-target)**2).mean()
                row[key+'_shift']=((after-original)**2).mean()
                if i==5 and box is rois[0] and key=='weaken':
                    direct=obj.copy()
                    direct[s]+=delta
                    buf=np.zeros_like(direct)
                    buf[np.ix_(k,k)]=fft2(direct*ey[:,None]*ex[None,:])[np.ix_(k,k)]*pupil
                    np.testing.assert_allclose(edited,intensity(ifft2(buf)[s]),atol=1e-11,rtol=1e-11)
            data.append(row)
    assert len(data)==162
    return pd.DataFrame(data)

def summary(c,out):
    labels=['before','weaken','boost','orthogonal']
    vals=c.groupby('method',sort=False)[labels].mean()
    pct=100*(vals.iloc[:,1:].div(vals.before,axis=0)-1)
    print('Change in held-out outer-ring loss in 6 fine-bar regions, %')
    print(pct.round(3).to_string())
    print('Max relative projection mismatch',c.relative_check.max())
    pct.to_csv(out/'probe_change.csv')
    d=c.groupby(['method','element','orientation'],sort=False)[labels].mean()
    e=100*(d.iloc[:,1:].div(d.before,axis=0)-1)
    e.to_csv(out/'probe_regions.csv')
    print(e.weaken.unstack(['element','orientation']).round(2).to_string())
    f=c.groupby(['method','fold'],sort=False)[labels].mean()
    print((100*(f.weaken/f.before-1)).unstack().round(2).to_string())

if __name__=='__main__':
    a=parse()
    a.out.mkdir(exist_ok=True,parents=True)
    with ZipFile(a.source) as z:
        rows=[]
        for f in a.folds:
            for method in a.names:
                df=analyze(z,f,method,a)
                rows.append(df)
            print('Checked fold',f,flush=True)
    all_scores=pd.concat(rows,ignore_index=True)
    all_scores.to_csv(a.out/'probe.csv',index=False)
    summary(all_scores,a.out)
