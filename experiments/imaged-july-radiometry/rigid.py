"""A strict per-light sensitivity check with independent tilt correction and partial pooling."""
from geometry import *
import pandas as pd
T=D/'tables'
def calibrate(k):
    d=pd.read_csv(T/'angle_leds.csv').query('condition=="measured" and fold==@k and na==0.15').copy()
    h=pd.read_csv(T/'angle_check.csv').query('condition=="measured" and fold==@k and na==0.15').set_index('ring')
    t=pd.read_csv(T/'paired_calibration.csv').set_index('fname')
    labels=info(k)[0][:97]
    ref=t.loc[labels[:16],'bf'].median()
    ratio={n:t.loc[n,'bf']/ref for n in labels[:16]}
    for ring,v in d.groupby('ring'):
        # Ridge shrinks uncertain LED slopes toward the pooled slope. Half weight at 20% of maximum template power.
        pooled=h.loc[ring,'slope']
        for q in v.itertuples():
            weight=q.xx/(q.xx+.2*v.xx.max()) if np.isfinite(q.slope) else 0
            ratio[q.fname]=pooled+weight*(q.slope-pooled) if weight>0 else pooled
    assert len(ratio)==97
    g=np.array([ratio[n] for n in labels])
    assert np.all(g>0)
    g/=np.exp(np.log(g[:16]).mean())
    out={j:np.exp(np.log(g[info(k)[1][:97]==j]).mean()) for j in (4,5,6)}
    out['relative']=g.tolist()
    return out
if __name__=='__main__':
    a={k:calibrate(k) for k in range(4)}
    (D/'inputs'/'rigid.json').write_text(json.dumps(a,indent=2))
    print([(k,v[4],v[5],v[6],min(v['relative']),max(v['relative'])) for k,v in a.items()])
