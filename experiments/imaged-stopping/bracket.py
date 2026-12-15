"""Evaluate direct image interpolation on alternative splits. No extra reconstruction is fit."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from evaluate import amplitude,view_score,VALID
ROOT=Path(__file__).resolve().parent

def compute(results):
    # All corrected observations converted back to the shared scale.
    path=results/'fold0'
    m=json.loads((path/'meta.json').read_text())
    data=dict(zip(m['fit']+m['withhold'],np.load(path/'observed.npy').astype(float)*(m['train_scale']/m['center_scale'])))
    rows=[]
    for design in ['interleaved','short_blocks','quadrants']:
        src=ROOT/'splits.json' if design=='interleaved' else ROOT/'tables'/f'proposal_{design}.json'
        for fold in json.loads(src.read_text())['folds']:
            fitted=set(fold['fit'])
            for n in fold['withhold']:
                count=sum(a[4:6]==n[4:6] for a in data)
                def neighbor(sign):
                    for gap in range(1,count):
                        neighbor_name=f'{n[:7]}{(int(n[7:9])+sign*gap)%count:02d}.npy'
                        if neighbor_name in fitted:return gap,neighbor_name
                    raise ValueError(n)
                lo,u=neighbor(-1)
                hi,v=neighbor(1)
                assert u!=v and n not in fitted
                pred=((hi*data[u]+lo*data[v])/(hi+lo)).clip(min=0)
                direct=np.mean((amplitude(pred[VALID])-amplitude(data[n][VALID]))**2)
                calibrated=view_score(pred,data[n])['mse']
                rows.append(dict(design=design,fold=fold['fold'],ring=int(n[4:6]),filename=n,
                         left=u,right=v,d_left=lo,d_right=hi,weight_left=hi/(lo+hi),strict=direct,mse=calibrated))
    df=pd.DataFrame(rows)
    assert len(df)==384 and not df.duplicated(['design','filename']).any()
    df.to_csv(ROOT/'tables/bracketing.csv',index=False)

def summarize():
    scores=pd.read_csv(ROOT/'tables/bracketing.csv')
    a=scores[scores.design=='interleaved'].merge(pd.read_csv(ROOT/'tables/neighbors.csv'),on='filename')
    np.testing.assert_allclose(a.mse,a.pair1,rtol=1e-5)
    table=scores.groupby('design')[['strict','mse']].mean()
    geom=pd.read_csv(ROOT/'tables/designs.csv').groupby('design')[['area_fraction','covered_twice','both_neighbors_in_training']].mean()
    tab=table.join(geom).loc[['interleaved','short_blocks','quadrants']]
    tab.to_csv(ROOT/'tables/design_summary.csv')
    print(tab.to_string())
    print('max relative difference',abs(a.mse/a.pair1-1).max())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path)
    args=p.parse_args()
    if args.results:compute(args.results)
    summarize()
