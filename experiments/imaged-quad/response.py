"""Post hoc projection and best single scale factor. Requires the paired test data."""
from quadstats import joined,read,save,pd,np

def run():
    p=joined("pairs")
    z=[]
    for (a,deg),g in p.groupby(['model','angle']):
        assert len(g)==128
        pos=(g.projection>0).sum()
        assert pos==g.pair_match.sum()
        h=g[['projection','blind_mse','change','delta_mse']].sum()
        # Full vectors over all test pairs, up to an identical scale factor.
        assert np.isclose(h.delta_mse,h.blind_mse+h.change-2*h.projection,rtol=1e-6)
        b=h.projection/h.change
        corr=h.projection/(h.change*h.blind_mse)**.5
        skill=1-h.delta_mse/h.blind_mse
        scaled_err=h.blind_mse+b*b*h.change-2*b*h.projection
        assert np.isclose(1-scaled_err/h.blind_mse,corr**2)
        z.append(dict(model=a,angle=deg,individual=g.correct.mean(),positive_pairs=pos,n=len(g),
          projected=h.projection/h.blind_mse,skill=skill,cosine=corr,oracle_scale=b,oracle_skill=corr**2))
    save("response",pd.DataFrame(z))
    for (a,m),g in read('intervention').query('angle == 45').groupby(['arm','mode']):
        print(a,m,(g.projection>0).sum(),len(g))
if __name__=='__main__':run()
