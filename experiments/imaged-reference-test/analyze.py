"""Check propagation of a constant and test coherent cross terms in July views."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
import sys,json,argparse
R=Path(__file__).resolve().parent
J=R.parent/'imaged-july-comparison'
sys.path.insert(0,str(J))
from evaluate import PHASES
from score import amplitude,calibrate
x,y=np.indices((224,224))
zone=(x>=32)&(y>=32)&(x<192)&(y<192)
patch=np.zeros_like(zone);patch[162:208,104:149]=True
rim=np.zeros_like(zone)
for a,b,c in [(484,544,225),(605,669,593),(243,290,588)]:
    rim[c//4-5:c//4+10,a//4-3:(b+3)//4+3]=True
def measure(p,obs):
    # Same partition and 4 calibrations as the archived global score.
    p=p.clip(min=0)
    vals=[]
    for sup,q in PHASES:
        g,b=calibrate(p[sup],obs[sup],True)
        e=(amplitude(g*p+b)-amplitude(obs))**2
        vals.append([e[q].mean(),e[q&zone].mean(),e[q&~zone].mean(),e[q&rim].mean(),g,b])
    return dict(zip(['mse','center','border','rim','gain','background'],np.mean(vals,axis=0)))
def run(cache):
    rows=[];scores=[];shapes=[];example=[]
    for k in range(4):
        path=J/'inputs'/f'fold{k}'
        m=json.loads((path/'meta.json').read_text())
        obs=np.load(path/'observed.npy')[97:].astype(float)*(m['train_scale']/m['center_scale'])
        for step in (200,1000):
            with np.load(cache/f'k{k}_{step}.npz') as z:
                full,dc,rest,flat,rounded=[z[t].astype(float) for t in ['full','dc','rest','unit','rounded']]
                dx,dy=z['shifts'];radius=np.hypot(dx,dy)
                flat/=z['onaxis'];rounded/=z['onaxis']
                cut=float(z['cut'])
                assert np.isfinite(flat).all()
                cross=full-dc-rest
                for i,name in enumerate(m['withhold']):
                    ring=int(name[4:6])
                    meta=dict(fold=k,step=step,filename=name,ring=ring)
                    row=dict(**meta,qx=dx[i],qy=dy[i],shift=radius[i],cut=cut,
                         ideal=expit((cut-radius[i])/.5)**2,axis_fraction=np.hypot(dx[i]-np.round(dx[i]),dy[i]-np.round(dy[i])),
                         rounded=rounded[i].mean(),err=float(z['relerr']),outer8_share=flat[i][(x<8)|(x>=216)|(y<8)|(y>=216)].sum()/flat[i].sum())
                    for suffix,sel in [('all',np.ones_like(zone)),('inner',zone),('border',~zone),('white',patch),('edges',rim)]:
                        u=flat[i][sel];v=full[i][sel];a=dc[i][sel];b=rest[i][sel];w=cross[i][sel]
                        row.update({f'{key}_{suffix}':value for key,value in dict(unit=u.mean(),unit_std=u.std(),
                          pred=v.mean(),dc=a.mean(),scattered=b.mean(),cross=w.mean(),dc_ratio=a.mean()/v.mean(),
                          cross_rms=np.sqrt(np.mean(w*w)),rms_relative=np.linalg.norm(w)/np.linalg.norm(v),
                          cross_over_modulation=w.std()/v.std()).items()})
                    rows.append(row)
                    if step==1000 and ring>=4:
                        if ring==4:example.append((flat[i],rounded[i],full[i],dc[i],cross[i],name))
                        # Distance to nearest crop boundary, in sensor pixels.
                        dist=np.minimum.reduce([x,y,223-x,223-y]).ravel()
                        def prof(u):return np.bincount(dist,weights=u.ravel())/np.bincount(dist)
                        curves=map(prof,[flat[i],dc[i],full[i],cross[i]**2,full[i]**2])
                        for j,(u,d,t,w,v) in enumerate(zip(*curves)):
                            shapes.append(dict(**meta,dist=j,unit=u,dc=d,pred=t,cross2=w,full2=v))
                    if ring>=4:
                        for label,pred in [('standard',full[i]),('no_dc',rest[i]),('incoherent',rest[i]+dc[i])]:
                            scores.append(dict(**meta,variant=label,**measure(pred,obs[i])))
            print(k,step,'complete',flush=True)
    base=pd.DataFrame(rows);v=pd.DataFrame(scores)
    keys=['fold','step','filename']
    ref=pd.read_csv(J/'tables'/'views.csv').query("arm=='SN' and ring>=4 and step!=500")
    match=ref.merge(v[v.variant=='standard'],on=keys,validate='1:1')
    assert len(match)==216 and len(v)==648 and len(rows)==256
    err=(match.mse_x/match.mse_y-1).abs().max()
    print('max rel versus archived scores',err)
    assert err<1.e-5
    arr=base.loc[(base.step==1000)&(base.ring==4)].sort_values('unit_all').iloc[len(example)//2]
    case=next(q for q in example if q[-1]==arr.filename)
    np.savez(R/'tables'/'example.npz',**dict(zip(['unit','rounded','full','dc','cross','name'],case)))
    base.to_csv(R/'tables'/'propagation.csv',index=False)
    v.to_csv(R/'tables'/'scores.csv',index=False)
    pd.DataFrame(shapes).to_csv(R/'tables'/'by_distance.csv',index=False)
    print(base[base.step==1000].groupby('ring')[['ideal','unit_all','unit_inner','outer8_share','rounded','dc_ratio_all','dc_ratio_inner','rms_relative_all','rms_relative_inner','rms_relative_edges']].median().to_string())
    print(v.groupby(['step','variant'])[['mse','center','border','rim']].mean())
    pairs=[]
    for step in (200,1000):
        for label in ['no_dc','incoherent']:
            for region in ['mse','center','border','rim']:
                sub=v[v.step==step].pivot(index=['filename','ring'],columns='variant',values=region).reset_index()
                for ring in [0,4,5,6]:
                    sample=sub if ring==0 else sub[sub.ring==ring]
                    a,b=sample.standard,sample[label]
                    pairs.append(dict(step=step,ring=ring if ring else 'all',variant=label,region=region,n=len(a),improved=(b<a).sum(),
                      standard=a.mean(),variant_score=b.mean(),change=100*(b.sum()/a.sum()-1),median=100*(b/a-1).median()))
    result=pd.DataFrame(pairs);result.to_csv(R/'tables'/'paired.csv',index=False)
    print(result[(result.ring=='all')].round(6).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=R/'cache')
    run(p.parse_args().cache)
