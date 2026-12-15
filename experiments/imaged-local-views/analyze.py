from pathlib import Path
import numpy as np,pandas as pd,sys,json
D=Path(__file__).resolve().parent;P=D.parent
O=D/'out';B=D/'prior'
sys.path.insert(0,str(P/'imaged-window'))
from sampling import LAYOUTS,bar_metrics,crop,rect,white
MODELS=['cnn','pixel','attention','point','local']
NEW=MODELS[2:]
def image(label,key):
    if key=='ref':
        if label=='july':
            z=np.load(P/'imaged-july-whole/observations.npy',mmap_mode='r')[0].astype(float)
            return crop(z,rect)/crop(z,white).mean()
        return (np.load(P/'imaged-inverse-demo/target.npy').astype(float)/.55)**2
    with np.load(O/(label+'.npz')) as f:
        a=f[key]
    return (a.astype(float)*(2/np.iinfo(a.dtype).max))**2
def summary():
    stats=[]
    for r in pd.read_csv(O/'july_raw.csv').itertuples():
        im=np.load(O/f'bars_{r.model}.npy').astype(float)**2/r.white
        row={'model':r.model,'rim':r.rim}
        for code,layout in LAYOUTS.items():
            bars=[b._replace(x=b.x+16-600,y=b.y+688-932) for b in layout.itertuples() if b.name.startswith('9.3')]
            results=[bar_metrics(im,f) for f in bars]
            for b in results:
                row[code+'_'+b['orientation']]=b['magnitude']
                row[code+'_phase_'+b['orientation']]=b['phase_error']
            row[code+'_strength']=np.mean([b['magnitude'] for b in results])
        stats.append(row)
    july=pd.DataFrame(stats)
    july.to_csv(O/'july.csv',index=False)
    print(july.round(4).to_string(index=False))
    f=pd.read_csv(O/'charts.csv')
    sc=pd.read_csv(O/'other.csv')
    dd=pd.read_csv(O/'deletion.csv')
    extra=pd.read_csv(O/'probes.csv')
    assert (len(f),len(sc),len(dd),len(extra))==(165,160,320,448),(len(f),len(sc),len(dd),len(extra))
    assert np.array_equal(np.loadtxt(D/'fit/counts.csv'),np.loadtxt(B/'counts.csv'))
    for new,prior,cols in [(july,pd.read_csv(B/'july.csv'),['model']),(f,pd.read_csv(B/'charts.csv'),['seed','model']),(sc,pd.read_csv(B/'other.csv'),['id','model']),(dd,pd.concat([pd.read_csv(B/'deletion.csv'),pd.read_csv(B/'spiral_deletion.csv')]),['seed','axis','model'])]:
        v=new[new.model.isin(MODELS[:3])].set_index(cols).sort_index().select_dtypes(include='number')
        u=prior[prior.model.isin(MODELS[:3])].set_index(cols).sort_index()[v.columns]
        assert v.index.equals(u.index)
        np.testing.assert_allclose(u.to_numpy(),v.to_numpy(),atol=.0002,rtol=.00003)
    print('Three reference models reproduce the earlier run.')
    metrics=['finest_intensity_rmse','whole_amplitude_rmse','halo_percent','planted_rim_percent','finest_gaps_of_four']
    summaries=[];details=[];dist=[]
    rng=np.random.default_rng(790346)
    for group,df in [('rings',f[f.case.isin(['rotate','aligned'])]),('spiral',f[f.case=='spiral'])]:
        s=df.groupby('model')[metrics].mean().loc[MODELS]
        s['rim_abs']=df.groupby('model').halo_percent.apply(lambda x:x.abs().mean())
        s['planted_abs']=df.groupby('model').planted_rim_percent.apply(lambda x:(x-18).abs().mean())
        s['four_gaps']=df.groupby('model').finest_gaps_of_four.apply(lambda x:(x==4).sum())
        d=dd[dd.seed.isin(df.seed)]
        for col in ['before','removed','delta']:s[col]=d.groupby('model')[col].mean()
        s['deletion_abs']=d.assign(err=(d.delta-1).abs()).groupby('model').err.mean()
        s['layout']=group
        summaries.append(s.reset_index())
        c=pd.concat([extra[extra.seed.isin(df.seed)],df[df.model.isin(NEW)].assign(probe='correct')],ignore_index=True)
        for key in NEW:
            t=c[c.model==key].pivot(index='seed',columns='probe',values='finest_intensity_rmse')
            for probe,data in t.items():
                if not data.notna().all():continue
                diff=data-t.correct
                details.append(dict(layout=group,model=key,probe=probe,rmse=data.mean(),penalty=diff.mean(),lower_with_true=int((diff>0).sum()),n=len(data)))
        for field in ['finest_intensity_rmse','whole_amplitude_rmse','halo_percent','rim_abs','planted_abs','before','removed','delta','wrong_angle','rotate90','angle_penalty','rotate_penalty']:
            if field in ['wrong_angle','rotate90','angle_penalty','rotate_penalty']:
                mode={'angle_penalty':'wrong_angle','rotate_penalty':'rotate90'}.get(field,field)
                mat=c[c.probe==mode].pivot(index='seed',columns='model',values='finest_intensity_rmse')
                if 'penalty' in field:mat-=c[c.probe=='correct'].pivot(index='seed',columns='model',values='finest_intensity_rmse')
            elif field in ('before','removed','delta'):
                mat=d.pivot_table(index='seed',columns='model',values=field)
            else:
                mat=df.assign(rim_abs=df.halo_percent.abs(),planted_abs=(df.planted_rim_percent-18).abs()).pivot(index='seed',columns='model',values=field)
            for key in mat:
                if key=='local':continue
                delta=(mat.local-mat[key]).to_numpy()
                lo,hi=np.quantile(delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1),[.025,.975])
                dist.append(dict(layout=group,metric=field,reference=key,local_minus_ref=delta.mean(),lower=lo,upper=hi,local_smaller=int((delta<0).sum()),n=len(delta)))
    for path,t in [('summary',pd.concat(summaries)),('sensitivity',pd.DataFrame(details)),('paired',pd.DataFrame(dist)),('other_mean',sc.groupby('model')[['whole','interior']].mean().loc[MODELS].reset_index())]:
        t.to_csv(O/(path+'.csv'),index=False)
        if path!='paired':print(t.round(5).to_string(index=False))
    print(pd.read_csv(O/'invariance.csv').max())
    t=pd.read_csv(O/'other_direction.csv')
    assert len(t)==288
    t['better']=(t.penalty>0).astype(int)
    s=t.groupby(['model','probe']).agg(correct=('correct','mean'),changed=('changed','mean'),
        penalty=('penalty','mean'),lower_with_true=('better','sum'),prediction_change=('prediction_change','mean'))
    s.to_csv(O/'other_direction_mean.csv')
    print(s.round(6).to_string())
if __name__=='__main__':summary()
