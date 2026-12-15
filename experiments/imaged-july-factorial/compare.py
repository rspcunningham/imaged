"""Paired LED sensitivity to the base choice and a summary of the individual strips."""
from summarize import *
def combine():
    pairs=[('Old','B')]+[(a,b) for a in ['Old','B'] for b in arms if b!='B']
    for flag in 'GAS':
        for a in arms:
            if flag in a:continue
            b=''.join(v for v in 'GAS' if v in a or v==flag)
            if (a,b) not in pairs:pairs.append((a,b))
    led=pd.read_csv(T/'led.csv').query('step==1000')
    v=led.set_index(['arm','filename']).sort_index()
    rows=[]
    for a,b in pairs:
        z=v.loc[a].join(v.loc[b],lsuffix='_ref',rsuffix='_new',how='inner')
        assert np.array_equal(z.fold_ref,z.fold_new)
        for label,q in [('all',z),('BF',z[z.ring_ref<=2]),('DF',z[z.ring_ref>=4])]+[(str(r),z[z.ring_ref==r]) for r in [4,5,6]]:
            for metric in ['mse','g9','detail','finest']:
                x,y=q[metric+'_ref'],q[metric+'_new']
                if not len(q):continue
                per_split=(y-x).groupby(q.fold_ref).mean()
                omissions=(y.sum()-y)/(x.sum()-x)-1
                rows.append(dict(reference=a,model=b,group=label,metric=metric,views=len(x),mean_ref=x.mean(),mean_new=y.mean(),change=y.mean()/x.mean()-1,median=(y/x-1).median(),improved=(y<x).sum(),low=omissions.min(),high=omissions.max(),splits_better=(per_split<0).sum()))
    pd.DataFrame(rows).to_csv(T/'paired_led.csv',index=False)
    q=pd.read_csv(T/'edges.csv')
    q.groupby(['step','arm','feature'])[['halo','trough','gap','local']].mean().to_csv(T/'edge_means.csv')
    q=pd.read_csv(T/'bars.csv').query('shift==0 and scale==1')
    q=q[q.feature.str.startswith('9.3')]
    q.groupby(['step','arm','registration','feature']).agg(gaps=('gaps','sum'),ordered=('ordered','sum'),corr=('corr','mean'),margin=('margin','mean'),gaps05=('gaps05','sum')).to_csv(T/'finest.csv')
    s=pd.read_csv(T/'scores.csv')
    a=s[s.step==200].set_index(['fold','arm'])
    b=s[s.step==1000].set_index(['fold','arm'])
    q=(b-a).dropna(subset=['halo'])
    q[['halo','trough','gaps','corr','fine_gaps','fine_corr','periodic','fine_periodic','loss','held','detail','finest','gm4','gm5','gm6']].reset_index().to_csv(T/'growth.csv',index=False)
if __name__=='__main__':combine()
