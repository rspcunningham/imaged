"""Artifact diagnostics and held-out scoring. Use the analysis Python environment."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import sys,json,argparse
import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
here=Path(__file__).resolve().parent
study=here.parent/'imaged-stopping'
sys.path.insert(0,str(study))
from evaluate import view_score,diagnostics,bar_response,TEMPLATE
from local import score_local

NAMES=['200','500','1000','plain','tv_0.0015','bright_0.035_tv_0.0015']
SECTIONS=[(484,544,225),(605,669,593),(243,290,588)]
WHITE=np.s_[648:832,416:596]
def units(x):
    im=np.abs(x.astype('complex128'))**2
    return im/im[WHITE].mean()

def outer_band(obj):
    low=gaussian_filter(units(obj),sigma=3.)
    dist=distance_transform_edt(low>.5)
    yy,xx=np.ogrid[:896,:896]
    return (dist>0)&(dist<=12)&(yy>40)&(yy<640)&(xx>85)&(xx<758)&~((yy>=115)&(yy<=325)&(xx>=574)&(xx<=712))

def profile(image):
    a=np.stack([image[y-12:y+35,x0:x1].mean(axis=1) for x0,x1,y in SECTIONS])
    assert a.shape==(3,47)
    return a

def unarchive(z,fold,s):
    return np.load(BytesIO(z.read(f'fold{fold}/'+s)))
def get_obj(z,fold,rule,base):
    k=int(rule) if rule.isdigit() else (500 if rule=='early' else 1000)
    with unarchive(z,fold,f'step{k:04d}/fit.npz') as snap:
        info=dict(snap)
    if not rule.isdigit():info['object']=np.load(base/f'fold{fold}'/(rule+'.npy'))
    return info

def object_metrics(info,mask):
    o=info['object']
    im=units(o)
    p=profile(im)
    d=diagnostics(info)
    r={k:d[k] for k in ['white_cv','white_mean','g8_median','g9_median']}
    for group in [8,9]:
        ori=np.array([[bar_response(im,box),bar_response(im,dict(box,orientation='X' if box['orientation']=='Y' else 'Y'))] for box in TEMPLATE['bar_rois'] if box['group']==group])
        r[f'g{group}_correct']=ori[:,0].mean()
        r[f'g{group}_opposite']=ori[:,1].mean()
        r[f'g{group}_wins']=(ori[:,0]>ori[:,1]).sum()
    return dict(**r,edge_pixels=mask.sum(),edge_p95=np.percentile(im[mask],95),
        edge_excess=np.mean(np.maximum(0,im[mask]-1)),edge_above_1p5=np.mean(im[mask]>1.5),
        overshoot=(p[:,12:26].max(axis=1)-1).mean(),
        trough=p[:,24:37].min(axis=1).mean(),dark_center=im[155:205,490:540].mean()),p

def source_for(method,a):
    if method=='early':return a.early
    return a.bright if method.startswith('bright') else a.work

def main(a):
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    with ZipFile(a.source) as z:
        objs=[];res=[];prof=[]
        for f in a.folds:
            m=json.loads(z.read(f'fold{f}/meta.json'))
            y=unarchive(z,f,'observed.npy')[97:].astype(float)*(m['train_scale']/m['center_scale'])
            # A rough common edge mask comes from the central LED, never the refined images.
            mask=outer_band(get_obj(z,f,'0',a.work)['object'])
            for method in a.names:
                root=source_for(method,a)
                params=get_obj(z,f,method,root)
                metrics,p=object_metrics(params,mask)
                info=dict(fold=f,method=method)
                metrics['fit_mse']=params['train_loss'].item() if method.isdigit() else pd.read_csv(root/f'fold{f}'/(method+'.csv')).iloc[-1].data_mse
                objs.append(dict(**info,**metrics))
                for i,v in enumerate(p):
                    for j,val in enumerate(v):prof.append(dict(**info,edge=i,offset=j-12,intensity=val))
                raw=np.load(root/f'fold{f}'/(method+'_pred.npy')).astype(float).clip(min=0.)
                assert len(raw)==32
                for n,pr,obs in zip(m['withhold'],raw,y,strict=True):
                    g=view_score(pr,obs)
                    u=score_local(pr,obs)
                    res.append(dict(**info,filename=n,ring=int(n[4:6]),global_loss=g['mse'],**u))
    c=pd.DataFrame(res);o=pd.DataFrame(objs);p=pd.DataFrame(prof)
    assert len(c)==len(o)*32 and not c.duplicated(['method','filename']).any()
    prev=pd.read_csv(study/'tables/region_scores.csv')
    old=pd.read_csv(study/'tables/scores.csv').query("group!='train'")
    for method in a.names:
        if not method.isdigit():continue
        s=c[c.method==method].set_index('filename')
        idx=s.index
        ref=prev[prev.step==int(method)].set_index('filename').loc[idx]
        score=old[old.step==int(method)].set_index('filename').loc[idx]
        np.testing.assert_allclose(s[['g8','g9','white']],ref[['g8','g9','white']],rtol=1e-4)
        np.testing.assert_allclose(s.global_loss,score.mse,rtol=1e-4)
    o.to_csv(out/'object_metrics.csv',index=False)
    c.to_csv(out/'scores.csv',index=False)
    p.to_csv(out/'edge_profiles.csv',index=False)
    outer=c[c.ring>=4]
    summary=o.groupby('method',sort=False).mean(numeric_only=True).drop(columns=['fold','edge_pixels'])
    summary['all_loss']=c.groupby('method').global_loss.mean()
    summary['outer_loss']=outer.groupby('method').global_loss.mean()
    summary['outer_g9_loss']=outer.groupby('method').g9.mean()
    summary['outer_g8_loss']=outer.groupby('method').g8.mean()
    summary['inner_loss']=c[c.ring<4].groupby('method').global_loss.mean()
    summary.to_csv(out/'summary.csv')
    print(summary.round(7).T.to_string())
    print('Outer LED losses at the finest bars by ring, x 1000')
    x=c.groupby(['method','ring']).g9.mean().unstack().loc[a.names]
    print((1000*x).round(5).to_string())
    x.to_csv(out/'fine_by_ring.csv')
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=here.parent/'imaged-stopping-models.zip')
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--bright',type=Path,required=True)
    p.add_argument('--early',type=Path)
    p.add_argument('--out',type=Path,default=here/'tables')
    p.add_argument('--names',nargs='+',default=NAMES)
    p.add_argument('--folds',nargs='+',type=int,default=range(4))
    return p.parse_args()

if __name__=='__main__':main(parse())
