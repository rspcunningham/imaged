from design import *
import pandas as pd
sys.path.insert(0,str(BASE/'imaged-window'))
from sampling import LAYOUTS,bar_metrics
def read(k):return pd.read_csv(RES/(k+'.csv'))
def summary_pairs():
    p=read('pairs')
    assert len(p)==3072 and not p.duplicated(['model','seed','angle']).any()
    assert all(g.seed.nunique()==128 for _,g in p.groupby(['model','angle']))
    rows=[]
    pick=np.random.default_rng(919239).integers(128,size=(5000,128))
    for (a,b),g in p.groupby(['model','angle']):
        g=g.sort_values('seed')
        e=g.blind_mse.mean()
        s=1-g.delta_mse.mean()/e
        h=g.projection.mean()/e
        assert abs(s-2*h+g.change.mean()/e)<1.e-7
        def ci(metric):
            u=g[metric].to_numpy()[pick].mean(1)/g.blind_mse.to_numpy()[pick].mean(1)
            return np.quantile(u,[.025,.975])
        l,r=ci('projection')
        rows.append(dict(model=a,angle=b,choice=g.correct.mean(),gain=h,low=l,high=r,skill=s,rmse=g.mse.mean()**.5,
                    swapped_rmse=g.wrong_mse.mean()**.5,magnitude=(g.change.mean()/e)**.5,
                    pair_match=g.pair_match.mean(),blind_lower_bound=e**.5))
    table('rotation_summary',rows)
    print('Pair response as % of true change')
    print((read('rotation_summary').pivot(index='model',columns='angle',values='gain')*100).round(5))
def july():
    rows=[]
    with np.load(RES/'july.npz') as imgs:
        for r in read('real').itertuples():
            image=imgs['bar_'+r.model].astype('d')**2/r.white
            assert np.array_equal(imgs[r.model][860:932,376:496],imgs['bar_'+r.model])
            row=dict(model=r.model,white=r.white,rim=r.rim)
            for code,layout in LAYOUTS.items():
                bars=[b._replace(x=b.x+16-600,y=b.y+688-932) for b in layout.itertuples() if b.name.startswith('9.3')]
                values=[bar_metrics(image,f) for f in bars]
                for v in values:
                    row[code+'_'+v['orientation']]=v['magnitude']
                    row[code+'_phase_'+v['orientation']]=v['phase_error']
                row[code+'_strength']=np.mean([v['magnitude'] for v in values])
            rows.append(row)
    table('july',rows)
    print('July');print(read('july').round(4).to_string(index=False))
def compare():
    df=read('charts')
    assert len(df)==342
    key=['model','case','seed']
    df=df[df.case!='nominal'].set_index(key)
    z=read('stripes')
    assert len(z)==672 and not z.duplicated(key+['axis']).any()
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
    df.to_csv(RES/'per_setup.csv',index=False)
    counts={'rings':24,'angles':12,'disk':12,'spiral':8}
    for group,gg in df.groupby('layout'):
        assert gg.seed.nunique()==counts[group] and len(gg)==counts[group]*6
    stat=df.drop(columns=['seed','case']).groupby(['layout','model']).mean()
    stat.to_csv(RES/'summary.csv')
    print(stat[['finest_intensity_rmse','halo_percent','finest_gaps_of_four','X','Y','shuffle_change','whole_amplitude_rmse']].round(4).to_string())
    axes=z.groupby(['layout','model','axis']).agg(n=('delta','size'),before=('before','mean'),removed=('removed','mean'),change=('delta','mean'),reversals=('reversal','sum'),rmse=('response_rmse','mean'),absolute_error=('absolute_error','mean'))
    axes.to_csv(RES/'axis.csv')
    ordinary=read('other')
    assert len(ordinary)==192
    other=ordinary[['model','whole','interior']].groupby('model').mean()
    other.to_csv(RES/'ordinary.csv')
    print(other.to_string())
    print('Reversals on ring layouts');print(axes.loc['rings']['reversals'])
    boots=[]
    rng=np.random.default_rng(73012)
    for layout,g in [*df.groupby('layout'),('ordinary',ordinary)]:
        vars=['interior','whole'] if layout=='ordinary' else ['finest_intensity_rmse','whole_amplitude_rmse','halo_percent','rim_error','true_rim_error','delta','absolute_error','X','Y','response_rmse','shuffle_change']
        draws=rng.integers(0,g.seed.nunique(),size=(5000,g.seed.nunique()))
        for measure in vars:
            t=g.pivot(index='seed',columns='model',values=measure)
            contrasts={b+'-'+a:t[b]-t[a] for a,b in ('AD','BE','CF','AB','AC','BC','DE','DF','EF')}
            def avg(m):return t[list(m)].mean(1)
            contrasts.update(fine=avg('DEF')-avg('ABC'),angles=avg('BE')-avg('AD'),disk=avg('CF')-avg('AD'))
            for key,v in contrasts.items():
                l,r=np.quantile(v.to_numpy()[draws].mean(1),[.025,.975])
                boots.append(dict(layout=layout,measure=measure,effect=key,n=len(v),delta=v.mean(),low=l,high=r,negative=(v<0).sum()))
    table('effects',boots)
def checks():
    from hashlib import sha256
    d=read('scenes');assert len(d)==N and d.base.nunique()==N and d.fine.nunique()==N and d.coords.nunique()==N
    print('Enrichment',d.changed.mean(),d.crops.sum()/(REPS*N))
    for a in ARMS:
        m=json.loads((RES/(a+'.json')).read_text())
        assert m['weights']==sha(RES/(a+'.pt'))
        tr=read(a+'_training')
        assert tr.observations.sum()==B*STEPS and tr.step.iloc[-1]==STEPS
    z=read('checks')
    assert len(z)==42 and max(z.permutation.max(),z['shift'].max())<1.e-4
    print('order/translation',z.permutation.max(),z['shift'].max())
if __name__=='__main__':
    summary_pairs()
    if '--pairs' not in sys.argv:
        checks();compare();july()
