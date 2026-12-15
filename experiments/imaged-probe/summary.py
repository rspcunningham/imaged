"""All comparisons keep paired members and repeated initializations together."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent/'results'
ARMS=['frozen','standard','white','square','second','cross']
TAGS=['two','continuous']

def summaries(tag):
    where=OUT if tag=='two' else OUT/tag
    names=[k for k in ARMS if k!='square' or tag=='two']
    items=[]; seeds=[]; effects=[]
    data=pd.concat([pd.read_csv(f) for f in sorted(where.glob('*.csv.gz'))],ignore_index=True)
    assert len(data)==1280*(1+3*(len(names)-1))
    assert len(data.drop_duplicates(['arm','init','id','angle','disk']))==len(data)
    data['test']=np.select([data.id<200000,data.disk==1],['prior','disk'],default='fresh')
    for (family,deg),g in data.groupby(['test','angle']):
        n=g.id.nunique()
        assert n==(256 if family!='prior' and deg in (0,45) else 128)
        ix=np.random.default_rng(331982).integers(n,size=(5000,n))
        by_arm={}
        for name in names:
            group=g[g.arm==name]
            assert group.id.nunique()==n
            gr=group.groupby('id').mean(numeric_only=True)
            by_arm[name]=gr
            record=dict(training=tag,test=family,angle=deg,arm=name,n=n)
            def score(q):
                return dict(recovery=q.projection.sum()/q.energy.sum(),skill=1-q.error.sum()/q.energy.sum(),
                            choice=q.correct.mean(),rmse=np.sqrt(q.mse.mean()),positive=q.positive.mean())
            raw=[]
            for init,b in group.groupby('init'):
                s=score(b)
                raw.append(s['skill'])
                seeds.append(dict(**record,init=init,**s))
            denom=gr.energy.to_numpy()[ix].sum(1)
            bs=1-gr.error.to_numpy()[ix].sum(1)/denom
            low,high=np.quantile(bs,[.025,.975])
            items.append(dict(**record,**score(gr),low=low,high=high,min_skill=min(raw),max_skill=max(raw)))
        for a,b in [('white','frozen'),('white','standard'),('second','white'),('second','square'),('cross','white')]:
            if b not in by_arm:continue
            d=by_arm[b].error-by_arm[a].error
            den=by_arm[a].energy
            assert np.allclose(den,by_arm[b].energy)
            lo,hi=np.quantile(d.to_numpy()[ix].sum(1)/den.to_numpy()[ix].sum(1),[.025,.975])
            effects.append(dict(training=tag,test=family,angle=deg,contrast=a+'-'+b,change=d.sum()/den.sum(),low=lo,high=hi))
    return list(map(pd.DataFrame,(items,seeds,effects)))

if __name__=='__main__':
    groups=list(zip(*(summaries(i) for i in TAGS[:1 if '--two' in sys.argv else 2])))
    for key,g in zip(('summary','individual','effects'),groups):
        s=pd.concat(g,ignore_index=True)
        s.to_csv(OUT/(key+'.csv'),index=False,float_format='%.9g')
        if key=='summary':
            print(s[(s.angle==45)&(s.test!='prior')].round(4).to_string(index=False))
            x=s.query('test=="prior" and arm=="frozen"')
            assert np.allclose(x.skill,.0042476668093877,atol=2e-6)
