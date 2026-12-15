"""Real July chart metrics using previous registrations, fixed across all runs."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
F=D.parent/'imaged-july-factorial'
sys.path.insert(0,str(F))
from metrics import calc_field, intensity, W, LABELS, GRID, LAYOUTS
from straightness import straight
modes=['network_gd','original','original_gd','network_adam']
def paths(steps):
    yield 'network',0,D/'network_gd/0000.npz'
    for n in steps:
        for arm in modes:
            f=D/arm/f'{n:04d}.npz'
            if f.exists():yield arm,n,f
def run():
    summary=[];allbars=[];edges=[];curves=[];checks=[];barscan=[]
    for arm,n,f in paths([10,50,100,200,500,1000]):
        z=np.load(f)['object']
        if arm=='network':assert np.array_equal(z.real,np.load(D/'network.npy')) and not np.any(z.imag)
        if arm=='original' and n in (200,500,1000):
            archived=np.load(J/'results/fold0/SN'/f'{n:04d}.npz')['object']
            checks.append(dict(step=n,relative_field=np.linalg.norm(z-archived)/np.linalg.norm(archived),
                absolute_rim_difference=abs(calc_field(f)[0]['halo']-calc_field(J/'results/fold0/SN'/f'{n:04d}.npz')[0]['halo'])))
        tag={'method':arm,'step':n}
        im=intensity(z)
        stats,strips,bars,profiles,samples=calc_field(f)
        for j,strip in enumerate(strips):
            edges.append({**tag,**strip})
            curves.extend(dict(**tag,feature=LABELS[j],offset=px,intensity=t) for px,t in zip(GRID,profiles[j]))
        rows=[]
        for r in bars:
            if r['shift']==0 and r['scale']==1:
                frame=LAYOUTS[r['registration']]
                b=next(b for b in frame.itertuples() if b.name==r['feature'])
                r.update(straight(im,b))
            rows.append({**tag,**r})
        allbars.extend(rows)
        table=pd.DataFrame(rows)
        for ref in ['bf','recon']:
            q=table.query('registration==@ref and shift==0 and scale==1')
            t=q[q.feature.str.startswith('9.3')]
            pref='fine_' if ref=='bf' else 'alternate_'
            stats[pref+'gaps']=int(t.gaps.sum())
            stats[pref+'stripe_fit']=t.stripe_fit.mean()
            stats[pref+'bend_rms']=t.bend_rms.mean()
            stats[pref+'weakest']=t.margin.min()
            if ref=='bf':
                stats['fine_x']=int(t[t.orientation=='X'].gaps.sum())
                stats['fine_y']=int(t[t.orientation=='Y'].gaps.sum())
                for b,v in zip(q.feature,samples):
                    barscan.extend(dict(**tag,feature=b,position=k,intensity=w) for k,w in zip(np.arange(-125,126)/100,v))
        for j,strip in enumerate(strips):stats['rim_'+str(j)]=strip['halo']
        stats['camera_objective']=float(np.load(f)['check_loss']) if n>0 else np.nan
        summary.append(dict(**tag,**stats))
    out=pd.DataFrame(summary)
    for stem,records in [('scores',summary),('bars',allbars),('edges',edges),('edge_profiles',curves),('bar_profiles',barscan),('replay_checks',checks)]:
        pd.DataFrame(records).to_csv(D/(stem+'.csv'),index=False)
    print(out[out.step.isin([0,200,500,1000])][['method','step','halo','local','fine_gaps','fine_gaps05','gaps','alternate_gaps','fine_stripe_fit','fine_bend_rms','fine_corr','white_cv']].round(4).to_string(index=False))
    print('Replay against archived original',checks)
if __name__=='__main__':run()
