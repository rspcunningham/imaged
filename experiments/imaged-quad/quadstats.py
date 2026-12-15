from base import *
import pandas as pd
sys.path.insert(0,str(BASE/'imaged-window'))
from sampling import LAYOUTS,bar_metrics
def read(name,where=OUT):
    return pd.read_csv(where/(name+'.csv'))
def joined(name):
    past=read(name,PREVOUT)
    return pd.concat([past[past.model.isin(list(ORDER))],read(name)],ignore_index=True)
def save(name,df):
    df.to_csv(OUT/(name+'.csv'),index=False)
def summaries(d,fields):
    rec=[]
    ix=np.random.default_rng(43122).integers(128,size=(5000,128))
    for key,g in d.groupby(fields):
        assert len(g)==128 and g.seed.nunique()==128
        g=g.sort_values('seed')
        norm=g.blind_mse.to_numpy()
        z=g.projection.to_numpy()
        skill=norm-g.delta_mse.to_numpy()
        def ci(x):
            return np.quantile(x[ix].sum(1)/norm[ix].sum(1),[.025,.975])
        low,high=ci(z);sl,sh=ci(skill)
        rec.append(dict(**dict(zip(fields,key)),gain=z.sum()/norm.sum(),low=low,high=high,
            skill=skill.sum()/norm.sum(),skill_low=sl,skill_high=sh,accuracy=g.correct.mean(),
            rmse=g.mse.mean()**.5 if 'mse' in g else np.nan))
    return pd.DataFrame(rec)
def contrasts(datasets):
    result=[]
    ix=np.random.default_rng(917771).integers(128,size=(5000,128))
    for key,g in datasets.items():
        z=g.pivot(index='seed',columns='model',values='projection')
        n=g.pivot(index='seed',columns='model',values='blind_mse')
        assert len(n)==128 and (n.max(1)-n.min(1)).abs().max()<1e-8
        n=n.iloc[:,0].to_numpy()
        loss=g.pivot(index='seed',columns='model',values='delta_mse')
        for a,b in ('QT','DV','DA','DN','AV','NU'):
            for label,x in [('gain',z[a]-z[b]),('skill',loss[b]-loss[a])]:
                x=x.to_numpy()
                lo,hi=np.quantile(x[ix].sum(1)/n[ix].sum(1),[.025,.975])
                result.append(dict(test=key,contrast=a+'-'+b,metric=label,delta=x.sum()/n.sum(),low=lo,high=hi))
    write('direction_effects',result)
def primary():
    g=joined('pairs')
    assert len(g)==4096
    r=summaries(g,['model','angle'])
    save('primary_summary',r)
    for k in ['gain','skill','accuracy']:
        print(k,r.pivot(columns='angle',index='model',values=k).loc[list(ORDER)].round(6),sep='\n')
    return g
def directions(g):
    sweep=joined('sweep')
    scan=summaries(pd.concat([g,sweep],ignore_index=True),['model','angle'])
    assert len(scan)==32+13*5
    save('angle_summary',scan)
    fr=joined('fresh')
    fresh=summaries(fr,['model','layout','mode'])
    assert len(fresh)==32
    save('fresh_summary',fresh)
    print(fresh.pivot(index='model',columns=['layout','mode'],values='gain').loc[list(ORDER)].round(5))
    other=read('intervention')
    knocked=summaries(other,['arm','angle','mode']).drop(columns='rmse')
    print(knocked.pivot(index='arm',columns=['angle','mode'],values='gain').round(5))
    save('intervention_summary',knocked)
    contrasts({**{str(a):d for a,d in g.groupby('angle')},**{k:d for k,d in fr[fr['mode']=='true'].groupby('layout')}})
    records=[]
    ix=np.random.default_rng(933185).integers(128,size=(5000,128))
    for (a,l),q in fr.groupby(['model','layout']):
        f=q.pivot(index='seed',columns='mode',values='projection')
        n=q.pivot(index='seed',columns='mode',values='blind_mse').true.to_numpy()
        d=(f.true-f.sign_scramble).to_numpy()
        lo,hi=np.quantile(d[ix].sum(1)/n[ix].sum(1),[.025,.975])
        records.append(dict(model=a,layout=l,sign_advantage=d.sum()/n.sum(),low=lo,high=hi))
    write('sign_effects',records)
def july():
    rows=[]
    with np.load(OUT/'july.npz') as imgs:
        for r in read('real').itertuples():
            image=imgs['bar_'+r.model].astype('d')**2/r.white
            assert np.array_equal(imgs['zoom_'+r.model],imgs['bar_'+r.model].astype(np.float16))
            row=dict(model=r.model,white=r.white,rim=r.rim)
            for code,layout in LAYOUTS.items():
                bars=[b._replace(x=b.x+16-600,y=b.y+688-932) for b in layout.itertuples() if b.name.startswith('9.3')]
                values=[bar_metrics(image,f) for f in bars]
                for v in values:
                    row[code+'_'+v['orientation']]=v['magnitude']
                    row[code+'_phase_'+v['orientation']]=v['phase_error']
                row[code+'_strength']=np.mean([v['magnitude'] for v in values])
            rows.append(row)
    old=read('july',PREVOUT); save('july',pd.concat([old[old.model.isin(list(ORDER))],pd.DataFrame(rows)]))
    print('July');print(read('july').round(4).to_string(index=False))
def compare():
    df=joined('charts')
    assert len(df)==456
    key=['model','case','seed']
    df=df[df.case!='nominal'].set_index(key)
    z=joined('stripes')
    assert len(z)==896 and not z.duplicated(key+['axis']).any()
    z['layout']=z.case.replace({'aligned':'rings','rotate':'rings'})
    z['reversal']=z.delta.lt(0).astype(int)
    z['absolute_error']=abs(z.delta-1.)
    z['shuffle_change']=z.shuffled-z.correct
    m=z.groupby(key).mean(numeric_only=True)
    np.testing.assert_allclose(df.finest_intensity_rmse,m.loc[df.index,'correct'],atol=2e-6,rtol=0)
    for nm in ('before','removed','delta','response_rmse','absolute_error','shuffle_change'):
        df[nm]=m[nm]
    for code in ('X','Y'):
        v=z[z.axis==code].set_index(key)
        df[code]=v.delta
        df[code+'_correct']=v.correct
        df[code+'_reversal']=v.reversal
    df['rim_error']=df.halo_percent.abs()
    df['true_rim_error']=(df.planted_rim_percent-18).abs()
    df=df.reset_index()
    df['layout']=df.case.replace({'aligned':'rings','rotate':'rings'})
    df.to_csv(OUT/'per_setup.csv',index=False)
    counts={'rings':24,'angles':12,'disk':12,'spiral':8}
    for group,gg in df.groupby('layout'):
        assert gg.seed.nunique()==counts[group] and len(gg)==counts[group]*8
    stat=df.drop(columns=['seed','case']).groupby(['layout','model']).mean()
    stat.to_csv(OUT/'summary.csv')
    print(stat[['finest_intensity_rmse','halo_percent','finest_gaps_of_four','X','Y','shuffle_change','whole_amplitude_rmse']].round(4).to_string())
    axes=z.groupby(['layout','model','axis']).agg(n=('delta','size'),before=('before','mean'),removed=('removed','mean'),change=('delta','mean'),reversals=('reversal','sum'),rmse=('response_rmse','mean'),absolute_error=('absolute_error','mean'))
    axes.to_csv(OUT/'axis.csv')
    ordinary=joined('other')
    assert len(ordinary)==256
    other=ordinary[['model','whole','interior']].groupby('model').mean()
    other.to_csv(OUT/'ordinary.csv')
    print(other.to_string())
    print('Reversals on ring layouts');print(axes.loc['rings']['reversals'])
    boots=[]
    rng=np.random.default_rng(73012)
    for layout,g in [*df.groupby('layout'),('ordinary',ordinary)]:
        vars=['interior','whole'] if layout=='ordinary' else ['finest_intensity_rmse','whole_amplitude_rmse','halo_percent','rim_error','true_rim_error','delta','absolute_error','X','Y','response_rmse','shuffle_change']
        draws=rng.integers(0,g.seed.nunique(),size=(5000,g.seed.nunique()))
        for measure in vars:
            t=g.pivot(index='seed',columns='model',values=measure)
            contrasts={b+'-'+a:t[b]-t[a] for a,b in ('TQ','VD','AD','ND','VA','UN','FD','FQ','VN','FN')}
            def avg(m):return t[list(m)].mean(1)
            for key,v in contrasts.items():
                l,r=np.quantile(v.to_numpy()[draws].mean(1),[.025,.975])
                boots.append(dict(layout=layout,measure=measure,effect=key,n=len(v),delta=v.mean(),low=l,high=r,negative=(v<0).sum()))
    write('effects',boots)
if __name__=='__main__':
    if sys.argv[1]=='primary':primary()
    if sys.argv[1]=='directions':directions(primary())
    if sys.argv[1]=='all':
        compare();july()
        checks=read('checks')
        assert len(checks)==28 and max(checks.permutation.max(),checks['shift'].max())<1.e-4
        assert len(read('angle_summary'))==97
        print('Checked translations, order and result counts')
