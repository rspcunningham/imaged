from base import *
ARMS=ALL
RES=OUT
table=write
import pandas as pd
sys.path.insert(0,str(BASE/'imaged-window'))
from sampling import LAYOUTS,bar_metrics
def read(k):return pd.read_csv(RES/(k+'.csv'))
def summary_pairs():
    p=read('pairs')
    assert len(p)==4096 and not p.duplicated(['model','seed','angle']).any()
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
            assert np.array_equal(imgs[r.model][860:932,376:496],imgs['bar_'+r.model].astype(np.float16))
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
    assert len(df)==456
    key=['model','case','seed']
    df=df[df.case!='nominal'].set_index(key)
    z=read('stripes')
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
    df.to_csv(RES/'per_setup.csv',index=False)
    counts={'rings':24,'angles':12,'disk':12,'spiral':8}
    for group,gg in df.groupby('layout'):
        assert gg.seed.nunique()==counts[group] and len(gg)==counts[group]*8
    stat=df.drop(columns=['seed','case']).groupby(['layout','model']).mean()
    stat.to_csv(RES/'summary.csv')
    print(stat[['finest_intensity_rmse','halo_percent','finest_gaps_of_four','X','Y','shuffle_change','whole_amplitude_rmse']].round(4).to_string())
    axes=z.groupby(['layout','model','axis']).agg(n=('delta','size'),before=('before','mean'),removed=('removed','mean'),change=('delta','mean'),reversals=('reversal','sum'),rmse=('response_rmse','mean'),absolute_error=('absolute_error','mean'))
    axes.to_csv(RES/'axis.csv')
    ordinary=read('other')
    assert len(ordinary)==256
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
            contrasts={b+'-'+a:t[b]-t[a] for a,b in ('FO','PL','RT','UV','LT','PR','RU','TV','OT','OV','OL','OP','OR','OU','FT','FV')}
            def avg(m):return t[list(m)].mean(1)
            contrasts.update(difference=avg('LTV')-avg('PRU'))
            for key,v in contrasts.items():
                l,r=np.quantile(v.to_numpy()[draws].mean(1),[.025,.975])
                boots.append(dict(layout=layout,measure=measure,effect=key,n=len(v),delta=v.mean(),low=l,high=r,negative=(v<0).sum()))
    table('effects',boots)
def checks():
    d=read('scenes')
    assert len(d)==1024 and d.base.nunique()==1024 and d['sample'].nunique()==1024 and d.k.nunique()==1024
    z=read('checks'); assert len(z)==56 and max(z.permutation.max(),z['shift'].max())<1.e-4
    print('Order and translation checks',z.permutation.max(),z['shift'].max())
    f=read('summary').query('model=="F"').sort_values('layout')
    old=pd.read_csv(SIX/'results/summary.csv').query('model=="F"').sort_values('layout')
    np.testing.assert_allclose(f.iloc[:,2:],old.iloc[:,2:],atol=.00001)
    prev=pd.read_csv(SIX/'results/july.csv').query('model=="F"')
    now=read('july').query('model=="F"')
    np.testing.assert_allclose(now.iloc[:,1:],prev.iloc[:,1:],atol=.001)
    a=read('train_pairs');b=read('disk_training')
    assert np.array_equal(a.id,b.seed) and np.allclose(a.angle_deg,b.angle,atol=1e-10)
    assert len(a)==4096 and a.angle_deg.nunique()==4096
    print('F scores match the previous experiment. Identical training angles.')
def pair_effects():
    new=read('fresh')
    assert len(new)==4096 and not new.duplicated(['layout','seed','model','mode']).any()
    stats=[]
    def rescore(name,g):
        g=g.sort_values('seed')
        assert g.seed.nunique()==128 and len(g)==128
        gain=g.projection.sum()/g.blind_mse.sum()
        skill=1-g.delta_mse.sum()/g.blind_mse.sum()
        raw=np.random.default_rng(81761).integers(0,128,(5000,128))
        ratio=lambda k:g[k].to_numpy()[raw].mean(axis=1)/g.blind_mse.to_numpy()[raw].mean(axis=1)
        a,b=np.quantile(ratio('projection'),[.025,.975])
        return dict(**name,choice=g.correct.mean(),gain=gain,low=a,high=b,skill=skill,rmse=g.mse.mean()**.5,pair_match=g.pair_match.mean())
    for (layout,mode,model),g in new.groupby(['layout','mode','model']):
        stats.append(rescore(dict(layout=layout,mode=mode,model=model),g))
    table('fresh_summary',stats)
    print('Fresh directions, fraction of change recovered')
    print(read('fresh_summary').pivot(index='model',columns=['layout','mode'],values='gain').loc[list(ALL)].round(5))
    full=read('pairs')
    scores=[]
    for name,g in [(str(ang),g) for ang,g in full.groupby('angle')]+[(l,g) for l,g in new[new['mode']=='true'].groupby('layout')]:
        gain=g.pivot(index='seed',columns='model',values='projection')
        norm=g.pivot(index='seed',columns='model',values='blind_mse')
        assert np.max(norm.max(1)-norm.min(1))<1.e-9
        ids=np.random.default_rng(229910).integers(0,128,(5000,128))
        for base,test in ['PL','RT','UV','LT','TV','LV','OT','OV','FT','FV']:
            z=(gain[test]-gain[base]).to_numpy()
            n=norm[test].to_numpy()
            lo,hi=np.quantile(z[ids].mean(1)/n[ids].mean(1),[.025,.975])
            scores.append(dict(test=name,contrast=test+'-'+base,effect=z.mean()/n.mean(),low=lo,high=hi))
    table('pair_effects',scores)
    orig=read('rotation_summary').query('model=="F"').sort_values('angle')
    ref=pd.read_csv(SIX/'results/rotation_summary.csv').query('model=="F"').sort_values('angle')
    np.testing.assert_allclose(orig.gain,ref.gain,atol=2e-6)
if __name__=='__main__':
    summary_pairs()
    if '--primary' not in sys.argv:pair_effects()
    if '--all' in sys.argv:compare();july();checks()
