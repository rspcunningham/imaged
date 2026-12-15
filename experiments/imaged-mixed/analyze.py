from common import *
import pandas as pd
sys.path.insert(0,str(BASE.parent/'imaged-window'))
from sampling import LAYOUTS,bar_metrics
def read(key):
    return pd.read_csv(RES/(key+'.csv'))
def pair_stat(d,pick=None):
    def m(k):
        v=d[k].to_numpy()
        return np.mean(v) if pick is None else v[pick].mean(1)
    e=m('blind_mse')
    gain=m('projection')/e
    return dict(rmse=m('mse')**.5,shared_rmse=m('shared_mse')**.5,swapped_rmse=m('wrong_mse')**.5,
        choice=m('correct'),gain=gain,skill=1-m('delta_mse')/e,
        magnitude=(m('change')/e)**.5,alignment=m('projection')/(e*m('change'))**.5,
        pair_match=m('pair_match'),diff_rmse=2*m('delta_mse')**.5,blind_rmse=e**.5)
def analyze_pairs():
    d=read('pairs')
    assert len(d)==512 and d.groupby('seed').model.nunique().min()==4
    all_stats={};samples={};effect=[]
    rng=np.random.default_rng(928304)
    pick=rng.integers(128,size=(5000,128))
    for arm in ARMS:
        z=d[d.model==arm].sort_values('seed')
        np.testing.assert_array_equal(z.seed,np.arange(100000,100128))
        all_stats[arm]=pair_stat(z);samples[arm]=pair_stat(z,pick)
        assert np.isclose(2*all_stats[arm]['gain']-all_stats[arm]['magnitude']**2,all_stats[arm]['skill'])
    for m in ('point','alt'):
        a=m+'0';b=m+'4'
        for k in all_stats[a]:
            delta=all_stats[b][k]-all_stats[a][k]
            low,high=np.quantile(samples[b][k]-samples[a][k],[.025,.975])
            effect.append(dict(model=m,metric=k,change=delta,low=low,high=high))
    q=pd.DataFrame(all_stats).T.rename_axis('model')
    q.to_csv(RES/'pair_summary.csv')
    routes=[]
    for arm,block in read('routes').groupby('model'):
        early=block.early.sum()/block.power.sum();late=block.late.sum()/block.power.sum()
        assert np.isclose(early+late,q.loc[arm,'gain'])
        routes.append(dict(model=arm,early_gain=early,late_gain=late,
            early_swap_rmse=block.early_swapped.mean()**.5,late_swap_rmse=block.late_swapped.mean()**.5))
    store_csv('path_summary',routes)
    store_csv('pair_effects',effect)
    print(q.round(7).to_string())
    print(pd.DataFrame(effect).round(7).to_string(index=False))
    return q

def evaluate_july():
    rows=[]
    with np.load(RES/'july.npz') as pred:
        for r in read('real').itertuples():
            image=pred[r.model][932:1004,600:720].astype(float)**2/r.white
            row=dict(model=r.model,white=r.white,rim=r.rim)
            for code,layout in LAYOUTS.items():
                bars=[b._replace(x=b.x+16-600,y=b.y+688-932) for b in layout.itertuples() if b.name.startswith('9.3')]
                result=[bar_metrics(image,f) for f in bars]
                for v in result:
                    row[code+'_'+v['orientation']]=v['magnitude']
                    row[code+'_phase_'+v['orientation']]=v['phase_error']
                row[code+'_strength']=np.mean([b['magnitude'] for b in result])
            rows.append(row)
    store_csv('july',rows)
    print(pd.DataFrame(rows).round(5).to_string(index=False))
def chart_stat():
    c=read('charts')
    assert len(c)==132
    f=c[c.seed!=0].copy().set_index(['model','seed'])
    d=read('deletions')
    d['deletion_error']=(d.delta-1).abs()
    for k in ('before','removed','delta','deletion_error'):
        f[k]=d.groupby(['model','seed'])[k].mean()
    angles=read('angle').pivot_table(index=['model','seed'],columns='probe',values='rmse')
    f['shuffle_change']=angles['shuffle']-angles.correct
    f['rotate_change']=angles.rotate90-angles.correct
    np.testing.assert_allclose(f.finest_intensity_rmse,angles.correct.reindex(f.index),atol=.00001,rtol=0)
    f['layout']=np.where(f.case=='spiral','spirals','rings')
    f['absolute_rim_error']=f.halo_percent.abs()
    f['true_rim_error']=(f.planted_rim_percent-18).abs()
    f=f.reset_index()
    f.to_csv(RES/'by_setup.csv',index=False)
    summary=f.drop(columns=['seed','case']).groupby(['layout','model']).mean()
    summary.to_csv(RES/'chart_summary.csv');print(summary.round(5).to_string())
    other=read('other')
    assert len(other)==128 and other.seed.nunique()==32
    stat=other.groupby('model')[['interior','whole']].mean()
    stat.to_csv(RES/'ordinary.csv')
    print(stat.round(6).to_string())
    effects=[]
    rng=np.random.default_rng(241359)
    for layout,data in [('rings',f[f.layout=='rings']),('spirals',f[f.layout=='spirals']),('scenes',other)]:
        for key in (['interior','whole'] if layout=='scenes' else ['finest_intensity_rmse','whole_amplitude_rmse','halo_percent','absolute_rim_error','true_rim_error','delta','deletion_error','shuffle_change']):
            pv=data.pivot(index='seed',columns='model',values=key)
            for m in ['point','alt']:
                v=pv[m+'4']-pv[m+'0']
                low,high=np.quantile(rng.choice(v,(5000,len(v))).mean(1),[.025,.975])
                effects.append(dict(layout=layout,model=m,metric=key,change=v.mean(),low=low,high=high,n=len(v),lower_with_loss=(v<0).sum()))
    store_csv('chart_effects',effects)

def train_checks():
    logs=[read(k+'_train') for k in ARMS]
    for x in logs:
        assert x.n.sum()==STEPS and x.step.iloc[-1]==STEPS
        assert np.array_equal(logs[0].batch_hash,x.batch_hash)
    for i in (0,2):
        for k in ['ordinary_rmse','paired_rmse','difference_rmse']:
            assert logs[i][k].iloc[0]==logs[i+1][k].iloc[0]
    a=pd.concat([log.assign(model=arm) for log,arm in zip(logs,ARMS)])
    q=a[a.step>1536].groupby('model')[['ordinary_rmse','paired_rmse','difference_rmse','clipped']].mean()
    print(q.round(6).to_string())
    print('All four arms used the same input bytes and targets.')
if __name__=='__main__':
    train_checks()
    analyze_pairs()
    chart_stat()
    evaluate_july()
