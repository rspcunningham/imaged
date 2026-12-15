"""Exploratory check using measured bright-field Fourier magnitudes only.
Use dark-corrected Bayer G at native sampling. Convert units to cycles on 224 sensor pixels.
"""
from pathlib import Path
import argparse,json
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.fft import fft2,fftshift
ROOT=Path(__file__).resolve().parent
J=ROOT.parent/'imaged-july-comparison'
def raw(g):
    a=g.astype(float)
    # Only interior is used. Matches cardinal interpolation for BGGR green.
    m=np.indices(a.shape).sum(axis=0)%2==0
    a[m]=sum(np.roll(a,j,axis=i) for i in (0,1) for j in (-1,1))[m]/4.
    return a
def spectrum(a,side):
    h,w=a.shape
    window=np.hanning(h)[:,None]*np.hanning(w)[None,:]
    a=(a-(window*a).sum()/window.sum())*window
    ft=abs(fftshift(fft2(a,s=(side,side))))
    cut=round(55*side/224)
    part=ft[side//2-cut:side//2+cut+1,side//2-cut:side//2+cut+1]
    return np.log(np.maximum(part,1e-9))
def estimate(arr,s,scale,ring,kind):
    # Remove sensor frequencies common to the views in a ring, including chart texture.
    x=arr-arr.mean(axis=0)
    w=1.0 if kind=='full' else 1.65
    x=gaussian_filter(x,(0,scale*.45,scale*.45))
    # Sample two matched sets of points immediately inside and outside the outer arc.
    # The second arc is its centrosymmetric copy in a real intensity spectrum.
    kx,ky=s
    mag=np.hypot(kx,ky);angle=np.arctan2(ky,kx)
    ang=np.linspace(-np.pi*.48,np.pi*.48,121)
    tests=[];surfaces=[]
    ss=np.arange(-4,4.01,.2);pupils=np.arange(22,30.01,.2)
    for i,theta in enumerate(angle):
        radius=mag[i]+ss[:,None,None];r=pupils[None,:,None]
        def sample(angle0,t):
            alpha=angle0+ang
            px=(radius*np.cos(angle0)+(r+t)*np.cos(alpha))*scale+x.shape[1]//2
            py=(radius*np.sin(angle0)+(r+t)*np.sin(alpha))*scale+x.shape[1]//2
            return map_coordinates(x[i],[py,px],order=1).mean(axis=-1)
        surface=sample(theta,-w)-sample(theta,w)
        surfaces.append(surface)
        # Orientation control at the unmodified radius with an orthogonal axis.
        eq=sample(theta+np.pi/2,-w)-sample(theta+np.pi/2,w)
        best=np.unravel_index(surface.argmax(),surface.shape)
        tests.append(dict(mode=kind,ring=ring,position=i,nominal=mag[i],shift=mag[i]+ss[best[0]],pupil=pupils[best[1]],
            score=surface[best],along=surface[20].max(),perpendicular=eq[20].max()))
    mean=np.mean(surfaces,axis=0)
    idx=np.unravel_index(mean.argmax(),mean.shape)
    stats=dict(mode=kind,ring=ring,nominal=mag.mean(),best_shift=mag.mean()+ss[idx[0]],best_pupil=pupils[idx[1]],
        expected_edge=mag.mean()+25.50,estimated_edge=mag.mean()+ss[idx[0]]+pupils[idx[1]],
        fixed_shift_pupil=pupils[mean[20].argmax()],max_score=mean.max(),score_at_nominal_angle_shift=mean[20].max())
    return np.array(surfaces),tests,stats
def run(path):
    folder=J/'inputs'/'fold0'
    m=json.loads((folder/'meta.json').read_text());names=m['fit']+m['withhold']
    d=np.load(folder/'kxy.npy')*224
    o=np.load(folder/'observed.npy',mmap_mode='r')
    dark=np.mean([np.load(path/f'darkG-{j:02}.npy') for j in [0,1,2]],axis=0)
    probes={};rows=[];stats=[]
    for ring,count in [(1,8),(2,12)]:
        files=[f'imG-{ring:02}-{i:02}.npy' for i in range(count)]
        ids=[names.index(f) for f in files]
        f=1232
        spectra=[]
        for idx,name in zip(ids,files):
            a=raw(np.load(path/name)-dark)
            roi=a[248:472,400:624]/.012/m['train_scale']
            assert np.allclose(roi[1:-1,1:-1],o[idx][1:-1,1:-1],atol=1e-6)
            spectra.append(spectrum(a,f))
        for mode,images,size in [('full',np.stack(spectra),f),('crop',np.stack([spectrum(o[i].astype(float),896) for i in ids]),896)]:
            surfaces,tests,stat=estimate(images,d[:,ids],size/224.,ring,mode)
            rows.extend(tests);stats.append(stat)
            probes[f'{mode}_{ring}']=np.mean(surfaces,axis=0)
            probes[f'{mode}_example_{ring}']=images[0]-images.mean(0)
            print(stat,flush=True)
    np.savez_compressed(ROOT/'tables'/'arcs.npz',**probes)
    pd.DataFrame(rows).to_csv(ROOT/'tables'/'led_arcs.csv',index=False)
    pd.DataFrame(stats).to_csv(ROOT/'tables'/'arc_check.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_folder',type=Path);run(p.parse_args().raw_folder)
