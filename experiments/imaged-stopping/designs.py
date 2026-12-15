"""Compare prospective holdout geometries without fitting any new models."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent
def main():
    info=json.loads((ROOT/'info.json').read_text())
    reference=json.loads((ROOT/'splits.json').read_text())
    led={row['filename']:row['led_positions'][0] for row in info['captures'] if row['led_positions']}
    assert len(led)==129
    groups={'all':set(led)}
    for name in ('interleaved','short_blocks','quadrants'):
        folds=[]
        allocation={}
        for ring in (1,2,4,5,6):
            names=[f for f in led if int(f[4:6])==ring]
            per_quarter=len(names)//4
            block={'interleaved':1,'short_blocks':2 if per_quarter%2==0 else 3,'quadrants':per_quarter}[name]
            for j,n in enumerate(names):
                assert int(n[7:9])==j
                allocation[n]=(j//block)%4
        for k in range(4):
            fit=[n for n in led if allocation.get(n)!=k]
            held=[n for n in led if allocation.get(n)==k]
            assert len(fit)==97 and len(held)==32
            groups[f'{name}_{k}']=set(fit)
            folds.append(dict(fold=k,fit=fit,withhold=held))
            if name=='interleaved':
                assert reference['folds'][k]['fit']==fit and reference['folds'][k]['withhold']==held
        if name!='interleaved':
            doc=dict(reference,folds=folds,split=f'Proposed {name} geometry only. See designs.py for allocation. Ring 3 and its dark are excluded.')
            (ROOT/'tables'/f'proposal_{name}.json').write_text(json.dumps(doc,indent=2)+'\n')
    grid=np.linspace(-.5,.5,3201)
    hits={k:np.zeros((len(grid),len(grid)),np.uint8) for k in groups}
    na=info['numerical_aperture']
    for name,pos in led.items():
        xyz=np.array([pos[a] for a in 'xyz'])
        x,y=(xyz/np.linalg.norm(xyz))[:2]
        i,j=grid.searchsorted([x-na,x+na])
        u,v=grid.searchsorted([y-na,y+na])
        circle=(grid[None,i:j]-x)**2+(grid[u:v,None]-y)**2<=na**2
        for key,s in groups.items():
            if name in s:hits[key][u:v,i:j]+=circle
    area=(hits['all']>0).sum()
    rows=[]
    for key,s in groups.items():
        if key=='all':continue
        coverage=(hits[key]>0).sum()/area
        both=0
        for n in led.keys()-s:
            m=sum(a[4:6]==n[4:6] for a in led)
            both+=int(all(f'{n[:7]}{(int(n[7:9])+a)%m:02d}.npy' in s for a in [-1,1]))
        rows.append(dict(design=key[:-2],fold=int(key[-1]),training=len(s),test=len(led)-len(s),
                         both_neighbors_in_training=both,area_fraction=coverage,covered_twice=(hits[key]>=2).sum()/area))
        print(key,both,round(coverage*100,3))
    with (ROOT/'tables/designs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
