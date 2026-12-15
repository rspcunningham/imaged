"""Measure shift dependence at fixed physical coordinates using intensities in white-reference units."""
from settings import *
from sampling import LAYOUTS,bar_metrics,crop,rect,white
import hashlib,sys,json
import numpy as np,pandas as pd

def load_case(k,case):
    data=D/k
    rows=pd.read_csv(data/(case+'_raw.csv'))
    assert len(rows)==66 and list(rows[['dy','dx']].itertuples(index=False,name=None))==[(i,j) for i in range(8) for j in range(8)]+[(0,8),(8,0)]
    white_level=.55**2 if case=='syn' else float((data/'white.txt').read_text())
    v=np.load(data/(case+'_crops.npy')).astype(float)**2/white_level
    if case=='syn':
        regions=v[:,:,11:54,11:54]
        primary='finest_intensity_rmse'
    else:
        rows['halo_percent']=100*(rows[['square','g81','g86']].mean(axis=1)/white_level-1)
        for name,layout in LAYOUTS.items():
            pair=[b._replace(x=b.x+16-600,y=b.y+688-932) for b in layout.itertuples() if b.name.startswith('9.3')]
            if name=='bf':
                regions=np.stack([v[:,round(b.y)-21:round(b.y)+22,round(b.x)-21:round(b.x)+22] for b in pair],axis=1)
            metrics=[[bar_metrics(frame,b) for b in pair] for frame in v]
            rows[name+'_modulation']=[np.mean([a['magnitude'] for a in m]) for m in metrics]
            for j,axis in enumerate('XY'):
                rows[name+'_'+axis]=[m[j]['magnitude'] for m in metrics]
                rows[name+'_angle_'+axis]=[np.angle(complex(m[j]['cosine'],m[j]['sine']),deg=True) for m in metrics]
        primary='bf_modulation'
    assert regions.shape==(66,2,43,43)
    # RMS change across grid placements. Contrast is averaged spatial SD in the two patterns, pooled in quadrature.
    ref=regions[0]
    rows['change_intensity']=np.sqrt(((regions-ref)**2).mean(axis=(1,2,3)))
    arr=regions[:64].reshape(8,8,-1)
    origin_mean=arr.mean(axis=(0,1))
    var=((arr-origin_mean)**2).mean()
    spatial=np.sqrt(regions[:64].var(axis=(-1,-2)).mean())
    parity=arr.reshape(4,2,4,2,-1).mean(axis=(0,2))
    share=((parity-origin_mean)**2).mean()/var if var>1.e-12 else np.nan
    grid=rows.iloc[:64]
    assert np.max(rows.change_intensity.iloc[64:])<.00002
    m=dict(model=k,chart=case,halo0=rows.halo_percent[0],halo_mean=grid.halo_percent.mean(),
           score0=rows[primary][0],score_mean=grid[primary].mean(),score_min=grid[primary].min(),score_max=grid[primary].max(),
           score_std=grid[primary].std(ddof=0),rms_shift=var**.5,spatial_contrast=spatial,
           shift_vs_contrast=var**.5/spatial,parity_share=share,
           control8=float(rows.change_intensity.iloc[64:].max()))
    for dist in [1,2,4]:
        m[f'shift{dist}']=np.sqrt(np.mean([np.mean((arr-np.roll(arr,dist,axis=axis))**2) for axis in (0,1)]))
    if case=='syn':
        m.update(gaps=rows.finest_gaps_of_four[0],perfect_count=int((grid.finest_gaps_of_four==4).sum()),
                 planted=rows.planted_rim_percent[0],whole_error=rows.whole_amplitude_rmse[0])
    else:
        m.update(alt_mod=rows.recon_modulation[0],alt_mod_mean=grid.recon_modulation.mean())
    if k in ['base','cnn']:
        old=pd.read_csv(ORIG/('grid.csv' if case=='syn' else 'july_grid.csv'))
        old=old[old.method==('cnn' if k=='cnn' else 'transformer')]
        for x in [primary,'halo_percent']:
            np.testing.assert_allclose(grid[x],old[x],atol=2e-4)
    rows.to_csv(data/(case+'_shifts.csv'),index=False)
    return m

def collect(keys):
    summary=[]
    for k in keys:
        meta=json.loads((D/k/'frozen.json').read_text())
        assert hashlib.sha256(file(k).read_bytes()).hexdigest()==meta['sha256']
        for case in ['syn','july']:summary.append(load_case(k,case))
    t=pd.DataFrame(summary)
    print(t.round(5).to_string(index=False))
    if all(k in keys for k in MODELS):t.to_csv(D/'summary.csv',index=False)
    else:t.to_csv(D/'progress.csv',index=False)
    return t
if __name__=='__main__':
    collect(sys.argv[1:] or MODELS+['cnn'])
