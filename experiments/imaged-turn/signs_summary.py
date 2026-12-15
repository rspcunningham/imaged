"""Paired changes in projected response when the signs of light coordinates are randomized."""
from base import *
import pandas as pd
def main():
    df=pd.read_csv(OUT/'fresh.csv')
    draws=np.random.default_rng(882061).integers(0,128,(5000,128))
    summary=[]
    for (layout,model),g in df.groupby(['layout','model']):
        grid=g.pivot(index='seed',columns='mode',values='projection')
        scale=g.pivot(index='seed',columns='mode',values='blind_mse')
        assert np.array_equal(scale['true'],scale.sign_scramble)
        z=(grid.sign_scramble-grid['true']).to_numpy()
        n=scale['true'].to_numpy()
        lo,hi=np.quantile(z[draws].sum(1)/n[draws].sum(1),[.025,.975])
        summary.append(dict(model=model,layout=layout,true=grid['true'].sum()/n.sum(),scramble=grid.sign_scramble.sum()/n.sum(),delta=z.sum()/n.sum(),low=lo,high=hi,absolute=np.abs(z).sum()/n.sum()))
    write('sign_effects',summary)
    print(pd.DataFrame(summary).round(5))
if __name__=='__main__':main()
