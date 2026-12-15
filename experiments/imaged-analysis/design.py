"""Predict sensitivity to local edits using fit files and candidate LED geometry alone.

No held-out measurements or per-view calibration estimates are read for selection.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.fft import fft2, ifft2
from detail_test import patch_params, white_box, prepare_counterfactuals, block_intensity, S, M, amplitude

ROOT=Path(__file__).resolve().parent
RES=ROOT.parent/'imaged-heldout'/'results'
KEYS=['fold','contrast','group','element','orientation']


def predict(folder):
    meta=json.loads((folder.parent/'views.json').read_text())
    manifest=json.loads((ROOT/'inputs'/'info.json').read_text())
    template=json.loads((ROOT/'inputs'/'mtf_template.json').read_text())
    caps={c['filename']:c for c in manifest['captures']}
    pitch=manifest['sensor_pixel_size']/manifest['magnification']
    z=np.load(folder/'object.npy').astype('complex128')
    params=np.load(folder/'parameters.npz')
    pupil=params['pupil_window'].astype('complex128')
    width=pupil.shape[-1]//2
    k=np.r_[0:width,-width:0]
    train_ring=np.array([int(s[4:6]) for s in meta['fit']])
    questions=[]
    for r in template['bar_rois']:
        if r['group'] not in (8,9): continue
        bar=patch_params(r,pitch*1000,k)
        white=white_box(r,template['normalization_rois']['white'],pitch*1000,k)
        change=next(d for a,b,d in prepare_counterfactuals(bar,z) if (a,b)==('aligned','full'))
        questions.append(('aligned_full',bar,change))
        src=z[white['block']]
        for label,sign in [('injected_plus',-1),('injected_minus',1)]:
            dst=src+sign*change
            dst/=np.maximum(1.,np.abs(dst))
            questions.append((label,white,dst-src))
    rows=[]
    for name in meta['withhold']:
        c=caps[name]
        ring=int(name[4:6])
        gain=float(np.median(params['gains'][train_ring==ring]))
        offset=float(np.median(params['offsets'][train_ring==ring]))
        pos=np.array([c['led_positions'][0][key] for key in 'xyz'])
        kx,ky=(pos[:2]/np.linalg.norm(pos)*pitch/c['wavelength']).astype('float32').astype(float)/S
        ex=np.exp(2j*np.pi*kx*np.arange(M))
        ey=np.exp(2j*np.pi*ky*np.arange(M))
        spectrum=fft2(z*ex[None,:]*ey[:,None])
        full=np.zeros_like(z)
        full[np.ix_(k,k)]=spectrum[np.ix_(k,k)]*pupil
        field=ifft2(full)
        for label,b,d in questions:
            r=b['roi']
            fy,fx=b['fy'],b['fx']
            update=(fy @ (d*ey[b['y'],None]*ex[None,b['x']]) @ fx.T)*pupil
            delta=fy.conj().T @ update @ fx.conj()/(M*M)
            source=field[b['block']]
            a=amplitude(gain*block_intensity(source)+offset)
            u=amplitude(gain*block_intensity(source+delta)+offset)
            rows.append(dict(fold=meta['fold'],view=name,led_ring=ring,exposure=c['exposure'],contrast=label,
                        group=r['group'],element=r['element'],orientation=r['orientation'],
                        forecast=np.mean((a-u)**2)))
    return pd.DataFrame(rows)


def main():
    completed=sorted(RES.glob('fold*/ring/fit.json'))
    df=pd.concat([predict(p.parent) for p in completed],ignore_index=True)
    assert np.isfinite(df.forecast).all() and len(df)==len(completed)*36*54
    df['specific']=df.groupby(KEYS+['led_ring']).forecast.rank('first',ascending=False)==1
    shared=df.groupby(['fold','contrast','led_ring','view'],as_index=False).forecast.mean()
    shared['shared']=shared.groupby(['fold','contrast','led_ring']).forecast.rank('first',ascending=False)==1
    df=df.merge(shared.drop(columns=['forecast']),on=['fold','contrast','led_ring','view'],validate='many_to_one')
    for policy in ['specific','shared']:
        assert (df[df[policy]].groupby(KEYS).size()==6).all()
        assert np.allclose(df[df[policy]].groupby(KEYS).exposure.sum(),.150)
    df.to_csv(ROOT/'acquisition_choices.csv',index=False)
    print('Scored',len(df),'candidate views across',len(completed),'folds.')


if __name__=='__main__':
    main()
