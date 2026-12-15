"""Apply established July held-out scoring. Amplitude alone needs nominal pupil and zero phase."""
from pathlib import Path
import sys,json
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
sys.path.insert(0,str(J))
from evaluate import view_score
from local import score_local,boxes,amplitude
meta=json.loads((J/'inputs/fold0/meta.json').read_text())
y=np.load(J/'inputs/fold0/observed.npy',mmap_mode='r')[97:].astype(float)*(meta['train_scale']/meta['center_scale'])
def process(f):
    key,n=f.stem.rsplit('_',1)
    v=np.load(f)
    rows=[]
    for i,led in enumerate(meta['withhold']):
        p=v[i].astype(float).clip(min=0)
        glob=view_score(p,y[i])
        loc=score_local(p,y[i])
        resid=amplitude(p*loc['gain']+loc['offset'])-amplitude(y[i])
        detail=np.mean([resid[area].var() for tag,area in boxes.items() if tag.startswith('g9e3')])
        rows.append(dict(method=key,step=int(n),filename=led,ring=int(led[4:6]),mse=glob['mse'],g9=loc['g9'],finest=detail))
    t=pd.DataFrame(rows)
    t.to_csv(f.with_suffix('.csv'),index=False)
    return t
def run():
    frames=[]
    for f in sorted((D/'held').glob('*.npy')):
        dst=f.with_suffix('.csv')
        if dst.exists() and dst.stat().st_mtime>f.stat().st_mtime:t=pd.read_csv(dst)
        else:t=process(f)
        frames.append(t)
    allrows=pd.concat(frames,ignore_index=True)
    assert np.isfinite(allrows[['mse','g9','finest']]).all().all()
    allrows.to_csv(D/'held_views.csv',index=False)
    stats=[]
    for (key,n),group in allrows.groupby(['method','step']):
        df=group[group.ring>3]
        assert len(group)==32 and len(df)==27
        s=dict(method=key,step=n,all32=group.mse.mean(),df27=df.mse.mean(),group9=df.g9.mean(),finest_detail=df.finest.mean())
        if key=='original':
            ref=pd.read_csv(J/'tables/reference_scores.csv').query('fold==0 and step==@n')
            r=group.merge(ref,on='filename')
            assert len(r)==32
            s['baseline_relative_delta']=abs(s['all32']/ref.mse.mean()-1)
        stats.append(s)
    scores=pd.DataFrame(stats)
    scores.to_csv(D/'held_scores.csv',index=False)
    print(scores.to_string(index=False))
if __name__=='__main__':run()
