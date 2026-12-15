"""Plot coordinates and fixed bar/edge scores inherited from the July studies."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
D=Path(__file__).resolve().parent
P=D.parent
J=P/'imaged-july-whole'
S=P/'imaged-synthetic'
DEMO=P/'imaged-inverse-demo'
F=P/'imaged-july-factorial'
X0,Y0=396,76
rect=(452,94,692,419)
white=(504,410,549,426)
dx=1.12/2.7
def crop(a,box):
    x,y,r,b=box
    k=a.shape[0]//360
    assert a.shape==(360*k,360*k) and k in (1,4)
    return a[(y-Y0)*k:(b-Y0)*k,(x-X0)*k:(r-X0)*k]
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
LABELS=['Square','8.1 Y','8.6 Y']
GRID=np.arange(-25,36)
STEPS=(200,500,1000)
LAYOUTS={n:pd.read_csv(F/'evaldata'/f'{n}.csv') for n in ['bf','recon']}
def profile(im,f,shift=0,scale=1):
    # Sample at subpixel locations along the normal to each triplet.
    u=np.arange(-125,126)/100
    v=np.linspace(-.6,.6,29)
    x,y=np.meshgrid(u*f.pitch*scale+shift,v*f.pitch*scale)
    if f.axis=='Y':x,y=y,x
    sample=map_coordinates(im,[y+f.y,x+f.x],order=1,mode='nearest')
    return u,sample.mean(0),sample
def bar_metrics(im,f,shift=0,scale=1):
    u,g,s=profile(im,f,shift,scale)
    # Mean over the inner half of each nominal dark stripe or bright gap.
    b0,g0,b1,g1,b2=[g[abs(u-x)<=.125].mean() for x in (-1,-.5,0,.5,1)]
    m0=g0-max(b0,b1)
    m1=g1-max(b1,b2)
    # Use exactly two cycles for quadrature and phase, without a fitted shift.
    valid=(u>=-1)&(u<1)
    phase=u[valid]*2*np.pi
    c,q=-2*np.mean(g[valid]*np.exp(1j*phase)).real,-2*np.mean(g[valid]*np.exp(1j*phase)).imag
    template=-np.cos(2*np.pi*u)
    corr=np.corrcoef(g,template)[0,1]
    pixels=s[:,valid]
    pixelcorr=np.corrcoef(pixels.ravel(),np.tile(template[valid],len(s)))[0,1]
    return dict(feature=f.name,group=int(f.name[0]),orientation=f.axis,
        pitch=f.pitch,cycles=896/f.pitch,bar0=b0,bar1=b1,bar2=b2,gap0=g0,gap1=g1,
        margin0=m0,margin1=m1,margin=min(m0,m1),ordered=int(min(m0,m1)>0),
        gaps=int(m0>0)+int(m1>0),gap_contrast=(m0+m1)/2,
        cosine=c,sine=q,magnitude=np.hypot(c,q),phase_error=abs(np.angle(c+1j*q,deg=True)),
        corr=corr,pixelcorr=pixelcorr)

def july(n=1000):
    data={'centre':np.load(J/'observations.npy',mmap_mode='r')[0].astype(float),
          'original':abs(np.load(J/f'original/{n:04d}.npz')['object'].astype(complex))**2}
    for k in ['cnn','transformer']:
        data[k]=np.load(D/f'july_{k}.npy').astype(float)**2
    return {k:v/crop(v,white).mean() for k,v in data.items()}

def synthetic():
    data={'truth':np.load(DEMO/'target.npy').astype(float)**2,
          'centre':np.load(DEMO/'views.npy',mmap_mode='r')[0].astype(float)-.03,
          'original':abs(np.load(S/'fits/A/1000.npz')['object'].astype(complex))**2}
    for k in ['cnn','transformer']:
        data[k]=np.load(D/f'syn_{k}.npy').astype(float)**2
    return {k:v/.55**2 for k,v in data.items()}

def evaluate():
    rows=[]; detail=[]; curves=[]
    data=july()
    data['original200']=july(200)['original']
    for k,image in data.items():
        if k=='centre':
            coord=(np.arange(1440)-1.5)/4
            image=map_coordinates(image,np.meshgrid(coord,coord,indexing='ij'),order=1,mode='nearest')
        peaks=[]; local=[]
        for label,(u,v,y) in zip(LABELS,EDGES):
            x1,x2,y=u+16,v+16,y+688
            g=image[y-25:y+36,x1:x2].mean(1)
            peak=g[25:39].max()
            peaks.append(100*(peak-1))
            local.append(100*(peak/g[-10:].mean()-1))
            for t,value in zip(range(-25,36),g):
                curves.append(dict(method=k,edge=label,x=t,intensity=value))
        m=dict(method=k,halo_percent=np.mean(peaks),square=peaks[0],rim_81=peaks[1],rim_86=peaks[2],
               local_halo=np.mean(local),white_cv=crop(image,white).std())
        for name,layout in LAYOUTS.items():
            bars=[]
            for b in layout.itertuples():
                if b.axis not in ('X','Y'):continue
                f=b._replace(x=b.x+16,y=b.y+688)
                a=bar_metrics(image,f)
                a.pop('cycles')
                detail.append(dict(method=k,placement=name,**a))
                if b.name.startswith('9.3'):bars.append(a)
            q=pd.DataFrame(bars)
            m[name+'_gaps']=q.gaps.sum()
            m[name+'_modulation']=q.magnitude.mean()
            m[name+'_mod_x'],m[name+'_mod_y']=q.magnitude
            m[name+'_phase_error']=q.phase_error.mean()
        rows.append(m)
    for fn,tab in [('july',rows),('july_bars',detail),('july_edges',curves)]:
        pd.DataFrame(tab).to_csv(D/(fn+'.csv'),index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    for fn in ['placements','grid']:
        table=pd.read_csv(D/(fn+'.csv'))
        cols=['finest_gaps_of_four','finest_intensity_rmse','halo_percent']
        if fn=='grid':cols.append('interior_change')
        print(fn,table.groupby('method')[cols].agg(['min','mean','max']).round(5).to_string())
    tab=pd.read_csv(D/'independent.csv')
    print(tab.groupby('method')[['rmse','interior']].mean())
    for metric in ['rmse','interior']:
        z=tab.pivot(index='scene',columns='method',values=metric)
        print(metric,'transformer wins',sum(z.transformer<z.cnn),'out of',len(z))
    tab.groupby(['family','method'])[['rmse','interior']].mean().to_csv(D/'by_family.csv')
if __name__=='__main__':evaluate()
