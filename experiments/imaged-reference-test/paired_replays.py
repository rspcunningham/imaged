"""Compare measured-phase initialization to original over all four splits, with per-LED controls."""
from replay_plot import *
def aggregate():
    frames=[]; measures=[]; areas=[]
    for k in range(4):
        suf='' if k==0 else f'_fold{k}'
        s=data(k).loc[arms[:2]].copy().reset_index()
        s['fold']=k
        frames.append(s)
        z=pd.read_csv(T/f'replay_views{suf}.csv').query('step==200 and arm!="minus"').copy()
        z['fold']=k
        measures.append(z)
        for a in arms[:2]:
            p=J/'results'/f'fold{k}'/'SN' if a=='standard' else R/'states'/('plus'+suf)
            prof=profile(np.load(p/'0200.npz')['object'])[:,25:39]
            for j,w in enumerate(prof):
                areas.append(dict(fold=k,arm=a,strip=j,peak=w.max()-1,position=w.argmax(),
                    integrated=np.maximum(w-1,0).sum()))
    f=pd.concat(frames,ignore_index=True);v=pd.concat(measures,ignore_index=True)
    assert len(v)==256 and v.filename.nunique()==128
    f.to_csv(T/'split_scores.csv',index=False)
    v.to_csv(T/'all_views.csv',index=False)
    a=pd.DataFrame(areas)
    a.to_csv(T/'edge_peaks.csv',index=False)
    print(f[['fold','arm','objective','halo','mse','bf','df','edges','outer_g9','bar']].round(7).to_string(index=False))
    print(f.groupby('arm').mean(numeric_only=True).round(7).to_string())
    print(a.groupby('arm').mean(numeric_only=True).round(4).to_string())
    print('Edges increasing',a.pivot(index=['fold','strip'],columns='arm',values='peak').eval('plus>standard').sum())
    rec=[]
    for key in ['mse','edge','g9']:
        for subset,keep in [('all',v.ring>0),('BF',v.ring<3),('DF',v.ring>3)]+[(str(j),v.ring==j) for j in (1,2,4,5,6)]:
            pair=v[keep].pivot(index='filename',columns='arm',values=key)
            s,p=pair.standard,pair.plus
            loo=100*((p.sum()-p)/(s.sum()-s)-1)
            rec.append(dict(metric=key,subset=subset,n=len(s),original=s.mean(),measured=p.mean(),
                       better=(p<s).sum(),change=100*(p.sum()/s.sum()-1),median=100*(p/s-1).median(),
                       loo_min=loo.min(),loo_max=loo.max()))
    g=pd.DataFrame(rec)
    g.to_csv(T/'paired_replays.csv',index=False)
    print(g.iloc[[0,1,2,8,9,10,16,17,18]].round(6).to_string(index=False))
if __name__=='__main__':aggregate()
