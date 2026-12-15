"""Factorial contrasts, sign consistency and position sensitivity."""
from metrics import *
def coherence(f,reg='bf'):
    # R2 of an unknown-phase sinusoid of known pitch over exactly two periods.
    # Orthogonal sine and cosine columns have equal variance 0.5. No window search.
    z=intensity(np.load(f)['object'])
    records=[]
    for b in LAYOUTS[reg].itertuples():
        if b.name[0]!='9':continue
        x,v,a=profile(z,b)
        sel=(x>=-1)&(x<1)
        block=a[:,sel]
        dot=(block*np.exp(2j*np.pi*x[sel])[None]).mean()
        r2=2*abs(dot)**2/block.var()
        assert -1e-6<=r2<=1.00001
        records.append(dict(feature=b.name,periodic=r2,amp=2*abs(dot),signed=-2*dot.real))
    return pd.DataFrame(records)
def more(s):
    out=[]
    for row in s.itertuples():
        path=D/'fits'/f'fold{row.fold}'/row.arm/f'{row.step:04d}.npz'
        co=coherence(path)
        co['fold']=row.fold;co['arm']=row.arm;co['step']=row.step
        out.append(co)
    c=pd.concat(out)
    c.to_csv(T/'stripe_shape.csv',index=False)
    keys=['fold','arm','step']
    h=c.groupby(keys).periodic.mean().rename('periodic').reset_index()
    h9=c[c.feature.str.startswith('9.3')].groupby(keys).periodic.mean().rename('fine_periodic').reset_index()
    return s.merge(h,on=keys).merge(h9,on=keys)
metrics=['halo','local','gap','trough','gaps','gaps05','ordered','corr','margin','pixelcorr','magnitude','periodic','fine_periodic',
         'fine_gaps','fine_gaps05','fine_corr','alt_corr','alt_gaps','arc_err','loss','held','bf_held','df_held','g9','detail','finest','detail_corr','finest_corr',
         'band_rms','outer_rms','white_cv','gm4','gm5','gm6','sdlog4','sdlog5','sdlog6','width','dx','dy','curve','radius','r1','r2','r4','r5','r6','rotation']
def contrasts(s):
    values=[]
    for toggle in 'GAS':
        for base in arms:
            if toggle in base:continue
            treat=''.join(i for i in 'GAS' if i in base or i==toggle)
            before=s[s.arm==base].set_index(['fold','step'])
            after=s[s.arm==treat].set_index(['fold','step'])
            for k,n in before.index.intersection(after.index):
                for m in metrics:
                    x=before.loc[(k,n),m];y=after.loc[(k,n),m]
                    if not np.isfinite([x,y]).all():continue
                    values.append(dict(toggle=toggle,off=base,on=treat,fold=k,step=n,metric=m,before=x,after=y,difference=y-x))
    e=pd.DataFrame(values)
    if e.empty:return
    e.to_csv(T/'contrasts.csv',index=False)
    for group,name in [(['toggle','step','metric'],'effects'),(['toggle','off','on','step','metric'],'pairs')]:
        a=e.groupby(group).agg(n=('difference','size'),before=('before','mean'),after=('after','mean'),delta=('difference','mean'),min_diff=('difference','min'),max_diff=('difference','max'),lower=('difference',lambda v:(v<0).sum()),higher=('difference',lambda v:(v>0).sum())).reset_index()
        a['pct_change']=100*a.delta/a.before.replace(0,np.nan)
        a.to_csv(T/f'{name}.csv',index=False)
def summarize():
    a=more(pd.read_csv(T/'runs.csv'))
    a.to_csv(T/'scores.csv',index=False)
    contrasts(a)
    s=a.groupby(['arm','step'])[metrics].mean().reset_index()
    s['folds']=a.groupby(['arm','step']).size().values
    s.to_csv(T/'means.csv',index=False)
    z=pd.read_csv(T/'bars.csv')
    z.groupby(['step','registration','shift','scale','arm'])[['corr','gaps','gaps05','margin','pixelcorr','ordered']].mean().to_csv(T/'sensitivity.csv')
    z.query('shift==0 and scale==1').groupby(['step','arm','feature','registration'])[['corr','gaps','gaps05','margin','pixelcorr','magnitude']].mean().to_csv(T/'features.csv')
    print(s[['step','folds','arm','halo','gaps','gaps05','corr','fine_gaps','fine_corr','alt_gaps','periodic','fine_periodic','held','detail','detail_corr','arc_err']].sort_values('step').round(5).to_string(index=False))
if __name__=='__main__':
    collect()
    summarize()
