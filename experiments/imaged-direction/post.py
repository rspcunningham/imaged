from charts_plot import *
def paths():
    ans=[]
    for stage in ('frozen','trained'):
        data=pd.read_csv(O/f'route_{stage}.csv')
        assert len(data)==128
        assert np.allclose(data.prior_rounds+data.final_pool,data.total)
        ans.append(dict(stage=stage,total=data.total.sum()/data.energy.sum(),
            early=data.prior_rounds.sum()/data.energy.sum(),late=data.final_pool.sum()/data.energy.sum(),
            early_swapped_rmse=data.swapped_early_mse.mean()**.5,late_swapped_rmse=data.swapped_late_mse.mean()**.5))
    rows=pd.DataFrame(ans)
    print(rows.to_string(index=False));rows.to_csv(O/'route_summary.csv',index=False)
def generalization():
    a=pd.read_csv(O/'transfer.csv'); b=pd.read_csv(O/'per_setup.csv')
    assert len(a)==64
    z=pd.concat([a.assign(stage='pairs'),b[b.model.isin(('point','alt'))].assign(stage='original')])
    data=z.groupby([np.where(z.case=='spiral','spirals','rings'),'model','stage'])[['finest_intensity_rmse','whole_amplitude_rmse','halo_percent']].mean()
    print(data.round(5).to_string())
    data.index.names=['layout','model','stage'];data.to_csv(O/'transfer_summary.csv')
    prev=pd.read_csv(O/'july.csv').set_index('model')
    prev=prev.loc[['point','alt'],['rim','bf_strength']]
    real=pd.read_csv(O/'tuned_july_raw.csv').set_index('model')
    layout=LAYOUTS['bf']
    bars=[b._replace(x=b.x+16-600,y=b.y+688-932) for b in layout.itertuples() if b.name.startswith('9.3')]
    with np.load(O/'july_specialized.npz') as f:
        for key,r in real.iterrows():
            im=f[key+'_bars'].astype(float)**2/r.white
            real.loc[key,'bf_strength']=np.mean([bar_metrics(im,b)['magnitude'] for b in bars])
        real=real.drop(columns=['white'])
        scores=pd.concat([prev.assign(stage='original'),real.assign(stage='pairs')])
        scores.to_csv(O/'july_transfer.csv');print(scores.round(5))
        fig=make(1402,592)
        text(fig,25,17,'July   /   Effect of extra training on direction pairs',18.4,ink,True)
        text(fig,25,56,'Separate copies received 2,048 further updates on the synthetic pairs alone. No version trained on July.',11.5,muted)
        for i,m in enumerate(['ref','point','point','alt','alt']):
            x=25+i*273
            new=i in (2,4)
            title='Centre LED' if not i else ('1×1' if m=='point' else 'Alternating')+(' + pairs' if new else '')
            text(fig,x,102,title,13.5,colors[m],True)
            if i:
                row=(real if new else prev).loc[m]
                desc=f'Rim {row.rim:.1f}%   /   Bars {row.bf_strength:.3f}'
            else:desc='Single exposure'
            text(fig,x,129,desc,10.7,muted)
            z=(f[m].astype(float)*2/255)**2 if new else image('july',m)
            panel(fig,x,158,258,z,1.30,interp='hanning' if i else 'bilinear')
        text(fig,25,537,'All panels use a common white reference region. Bars measure contrast at the finest spacing. Strong contrast can include distorted features.',11,muted)
        save(fig,'July-transfer')
if __name__=='__main__':paths();generalization()
