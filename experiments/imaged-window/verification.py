from settings import *
import json,hashlib,pandas as pd,numpy as np
t=pd.read_csv(D/'summary.csv')
r=pd.read_csv(D/'independent.csv')
rows=[]
for k in MODELS+['cnn']:
    assert len(t[t.model==k])==2
    if k!='cnn':
        d=pd.read_csv(D/k/'training.csv')
        assert len(d)==100 and d.scenes_seen.iloc[-1]==2048
        h=np.loadtxt(D/k/'counts.csv')
        assert h.sum()==100000 and h.min()>0
        assert len(r[r.model==k])==64
    assert hashlib.sha256(file(k).read_bytes()).hexdigest()==json.loads((D/k/'frozen.json').read_text())['sha256']
    for case in ['syn','july']:
        z=np.load(D/k/f'{case}_crops.npy').astype(float)
        q=z[:64].reshape(8,8,-1)
        groups=8 if k in ('base','wide') else (2 if k in ('slide','both') else 1)
        change=np.max(abs(q-q[:groups,:groups][np.arange(8)[:,None]%groups,np.arange(8)[None,:]%groups]))
        print(k,case,'grid period',groups,'max disagreement within equivalent positions',change)
        assert change<3.e-5
    u=t[t.model==k].set_index('chart')
    s,j=u.loc['syn'],u.loc['july']
    rows.append(dict(model=k,synthetic_mean_error=s.score_mean,synthetic_no_shift=s.score0,synthetic_shift=s.rms_shift,
                     synthetic_strong_gaps=s.perfect_count,synthetic_rim=s.halo_mean,
                     july_shift=j.rms_shift,july_modulation=j.score_mean,july_rim=j.halo_mean,
                     scene_error=r[r.model==k].rmse.mean(),interior=r[r.model==k].interior.mean()))
z=pd.DataFrame(rows).rename(columns={'synthetic_strong_gaps':'synthetic_4_of_4_count'})
z.to_csv(D/'overview.csv',index=False)
print(z.round(5).to_string(index=False))
