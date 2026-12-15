"""Spatial controls for the optimizer comparison, using only saved fields."""
from measure import *
from compare import STARTS,CODES
from metrics import diagnostics
import pandas as pd,argparse
CORE=plain.copy()
for box in meta['squares']:
    if box['kind']=='plain':
        r=np.maximum(abs(y-box['cy']),abs(x-box['cx']))
        CORE[(r>19)&(r<=35)]=False
assert CORE.sum()==3*39**2
def rms(z):return np.sqrt((z*z).mean())
def main(final=False):
    records=[];curves=[];edgelist=[];barlist=[];grid=[];references=[]
    for st in STARTS:
        for code in CODES:
            arm=st+'_'+code
            path=P/'fits'/arm
            if not path.exists():continue
            trace=pd.read_csv(path/'trace.csv').set_index('step')
            for step in (0,20,50,100,200,500,1000):
                f=path/f'{step:04d}.npy'
                if not f.exists() or step not in trace.index:
                    if final:raise ValueError(f)
                    continue
                a=np.load(f)
                assert a.min()>=0 and a.max()<=1 and np.isfinite(a).all()
                for k,v in metrics(a).items():assert abs(trace.loc[step,k]-v)<1e-8
                prof=(a[Y,X].astype(float)**2).mean(2)/WHITE**2
                for edge in range(12):
                    pk=prof[edge,14:28].argmax()+14
                    face=edge%4
                    pos=(X if face%2==0 else Y)[edge,pk,22]
                    ph=(pos if face<2 else -pos-1)%4
                    grid.append(dict(start=st,method=code,step=step,edge=edge,grid_phase=ph,delta=u[pk],peak_abs=prof[edge,pk]-1))
                det=diagnostics(a*np.exp(1j*ph0),arm,step,curves,edgelist,barlist)
                assert abs(det['peak_plain']-trace.loc[step,'halo'])<3e-6
                row=dict(start=st,method=code,step=step,**trace.loc[step].to_dict())
                row.update(core_amplitude_rms=rms(a[CORE]/WHITE),core_pinned=(a[CORE]==0).mean(),all_dark_rms=rms(a[dark]/WHITE),
                   interior_dark_intensity=(a[CORE].astype(float)**2).mean()/WHITE**2,
                   physical_amplitude_rmse=rms((a.astype(float)-a0)/WHITE),
                   physical_intensity_rmse=rms((a.astype(float)**2-a0.astype(float)**2)/WHITE**2))
                for k in ['amplitude_rmse','intensity_rmse','width_plain','shift_plain','mae_plain','peak_slant','excess_planted',
                          'profile_rmse_plain','g8_rmse','g9_rmse','g9_projection','white_cv']:row[k]=det[k]
                records.append(row)
                if arm=='native_sa':
                    original=P.parent/'fits/A'/f'{step:04d}.npz'
                    if original.exists():
                        z=np.load(original)
                        orig=abs(z['object'])
                        references.append(dict(step=step,reference_loss=float(z['train']),actual_loss=row['loss'],relative_amp_delta=rms(a-orig)/rms(orig),
                              reference_peak=metrics(orig)['halo'],actual_peak=row['halo']))
    df=pd.DataFrame(records)
    for name,rows in {'diagnostics':records,'profiles':curves,'edges':edgelist,'bars':barlist,'grid':grid,'replay':references}.items():
        pd.DataFrame(rows).to_csv(P/'tables'/(name+'.csv'),index=False)
    print(df.query('step in [200,1000]')[['start','method','step','halo','loss','dark_rms','core_amplitude_rms','dark_adjacent','clear_2','g9_rmse','excess_planted','physical_intensity_rmse']].round(7).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true')
    main(ap.parse_args().final)
