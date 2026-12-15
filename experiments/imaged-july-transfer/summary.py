"""Checks used in the short report."""
from common import *
def summaries():
    s=pd.read_csv(T/'swaps.csv')
    q=s.query('operation=="both" or operation=="baseline"').pivot_table(index=['fold','feature'],columns='band',values='peak')
    assert (q['1000']>q['44']).all()
    if (J/'tables/views.csv').exists():
        d=pd.read_csv(T/'led_scores.csv')
        v=pd.read_csv(J/'tables/views.csv').query("arm=='SN' and step==1000")
        assert np.max(abs(d.query('condition=="base"').sort_values('view').mse.values-v.sort_values('filename').mse.values))<1.e-9
    d=pd.read_csv(T/'led_scores.csv')
    u=d.pivot(index=['ring','fold','view'],columns='condition',values='mse')
    rows=[]
    for m in u.columns:
        for a,b in u.groupby(level=0):
            r=(b[m]/b.base-1)*100
            rows.append(dict(condition=m,ring=a,views=len(b),higher_loss=sum(r>0),
                loss=b[m].mean(),base=b.base.mean(),change=100*(b[m].mean()/b.base.mean()-1),
                median_pct=r.median(),higher_folds=sum(b.groupby(level=1)[m].sum()>b.groupby(level=1).base.sum())))
    pd.DataFrame(rows).to_csv(T/'led_summary.csv',index=False)
    s.groupby(['band','operation'])[['peak','dip','contrast','gap','fixed','unscaled','local','white']].mean().to_csv(T/'swap_summary.csv')
    b=pd.read_csv(T/'bands.csv')
    df=b.query('axis=="all" and step!=800 and signal=="field"')
    df.query('method=="full"').groupby(['step','low'])[['mod','rms','real','imag','coherence','angle_mae','phase_cos','phase_cos_x']].mean().to_csv(T/'field_summary.csv')
    d=df[~df.method.isin(['no86','no9','no86or9','square','only9','coarse','column','noSquare','no81','noEdges'])]
    g=d.groupby(['method','step','low'])[['mod','rms','coherence','angle_mae']].mean()
    g.groupby(level=[1,2]).agg(['min','max']).to_csv(T/'sensitivity.csv')
    print(g.xs(1000,level='step').groupby('low').agg(['min','max']).loc[32:52].round(3).to_string())
    print('swap 44-48, percentage point change by feature',100*(q['1000']-q['44']).groupby(level=1).mean())
    print('bf and recon',np.linalg.norm(pd.read_csv(T/'bf.csv')[['x','y']].values-pd.read_csv(T/'recon.csv')[['x','y']].values,axis=1))
    print(pd.read_csv(T/'field_summary.csv').query('low in (36,40,44,48)').round(3).to_string(index=False))
if __name__=='__main__':summaries()
