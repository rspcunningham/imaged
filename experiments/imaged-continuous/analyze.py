from pathlib import Path
import numpy as np,pandas as pd,sys,json
D=Path(__file__).resolve().parent;P=D.parent
sys.path.insert(0,str(P/'imaged-window'))
from sampling import LAYOUTS,bar_metrics,crop,rect,white
MODELS=['cnn','pixel','linear','nonlinear','attention']
NEW=MODELS[2:]
def image(folder,label,key):
    if key=='ref' and label!='july':return (np.load(P/'imaged-inverse-demo/target.npy').astype(float)/.55)**2
    if key=='ref':z=np.load(folder/'july_raw.npy').astype(float)
    else:z=np.load(folder/(label+'_'+key+'.npy')).astype(float)**2
    return z/(crop(z,white).mean() if label=='july' else .55**2)
def july(folder):
    scores=[]
    for key in MODELS:
        im=image(folder,'july',key)
        edges=[im[h:h+14,l:r].mean(1).max() for l,r,h in [(500,560,913),(621,685,1281),(259,306,1276)]]
        row={'model':key,'rim':(np.mean(edges)-1)*100}
        for code,layout in LAYOUTS.items():
            bars=[b._replace(x=b.x+16,y=b.y+688) for b in layout.itertuples() if b.name.startswith('9.3')]
            results=[bar_metrics(im,f) for f in bars]
            for b in results:
                row[code+'_'+b['orientation']]=b['magnitude']
                row[code+'_phase_'+b['orientation']]=b['phase_error']
            row[code+'_strength']=np.mean([b['magnitude'] for b in results])
        scores.append(row)
        if key in ['cnn','pixel']:
            f=pd.read_csv(P/'imaged-window'/key/'july_shifts.csv').iloc[0]
            np.testing.assert_allclose([row['rim'],row['bf_X'],row['bf_Y']],[f.halo_percent,f.bf_X,f.bf_Y],atol=.0003)
    s=pd.DataFrame(scores)
    s.to_csv(folder/'july.csv',index=False)
    print('july\n',s.round(4).to_string(index=False))
    return s
def summary(folder):
    f=pd.read_csv(folder/'charts.csv'); f=f[f.case!='nominal']
    j=july(folder)
    if not (folder/'other.csv').exists():return
    spiral=f.loc[f.case=='spiral']
    assert len(spiral)==40
    spiral.groupby('model').mean(numeric_only=True).drop(columns='seed').loc[MODELS].to_csv(folder/'spiral.csv')
    print('spiral',spiral.groupby('model').mean(numeric_only=True).round(4))
    f=f.loc[f.case!='spiral']
    s=f.groupby('model').mean(numeric_only=True).loc[MODELS].drop(columns='seed')
    s['mean_abs_plain_rim_error']=f.groupby('model').halo_percent.apply(lambda x:x.abs().mean())
    s['mean_abs_planted_rim_error']=f.groupby('model').planted_rim_percent.apply(lambda x:(x-18).abs().mean())
    s['four_of_four']=f.groupby('model').finest_gaps_of_four.apply(lambda g:sum(g==4))
    s['best_fine_count']=f.loc[f.groupby('seed').finest_intensity_rmse.idxmin()].model.value_counts().reindex(MODELS,fill_value=0)
    for col in ['finest_intensity_rmse','halo_percent','whole_amplitude_rmse']:
        s[col+'_sd']=f.groupby('model')[col].std()
    s['other_interior']=pd.read_csv(folder/'other.csv').groupby('model').interior.mean()
    s['other_whole']=pd.read_csv(folder/'other.csv').groupby('model').whole.mean()
    dd=pd.read_csv(folder/'deletion.csv')
    for key in ['before','removed','delta']:s[key]=dd.groupby('model')[key].mean()
    s=s.join(j.set_index('model')[['rim','bf_strength','bf_X','bf_Y']].add_prefix('july_'))
    s.to_csv(folder/'summary.csv')
    print(s.T.round(4).to_string())
    print(f.groupby(['case','model']).mean(numeric_only=True).round(4).to_string())
    c=pd.read_csv(folder/'probes.csv'); c=pd.concat([c,f[f.model.isin(NEW)].assign(probe='97')],ignore_index=True)
    s=c.groupby(['model','probe']).mean(numeric_only=True).drop(columns='seed')
    s.to_csv(folder/'sensitivity.csv')
    print(s.round(4).to_string())
    for key in NEW:
        sub=c[c.model==key].pivot(index='seed',columns='probe',values='finest_intensity_rmse')
        print(key,'lower with correct k',(sub['97'].to_numpy()[:,None]<sub.to_numpy()).sum(0),sub.columns.to_list())
    print(pd.read_csv(folder/'invariance.csv').max())
if __name__=='__main__':summary(D/(sys.argv[1] if len(sys.argv)>1 else 'out'))
