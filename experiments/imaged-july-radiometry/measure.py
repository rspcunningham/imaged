"""Fixed image measurements on saved fields. No registration is estimated from a test fit."""
from geometry import *
from scipy.ndimage import map_coordinates
from scipy.fft import fft2
import pandas as pd
T=D/'tables'
W=np.s_[648:832,416:596]
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
LABELS=['Square','8.1 Y','8.6 Y']
GRID=np.arange(-25,36)
STEPS=(200,500,1000)
LAYOUTS={n:pd.read_csv(D/'inputs'/f'{n}.csv') for n in ['bf','recon']}
freq=np.rint(np.fft.fftfreq(896)*896)
radii=np.hypot(freq[:,None],freq)
band=(radii>=40)&(radii<60)
def source(arm,k,n):
    root=J/'results'/f'fold{k}'/'SN' if arm=='SN' else D/'fits'/arm/f'fold{k}'
    return root/f'{n:04d}.npz'
def intensity(z):
    i=abs(z.astype(complex))**2
    return i/i[W].mean()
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
def collect():
    images=[];curves=[];measurements=[];barcurves=[];gains=[]
    for k in range(4):
        led,ring,_=info(k)
        ring=ring[:97]
        for n in STEPS:
            for arm in ['SN','paired','geometry','rigid']:
                path=source(arm,k,n)
                if not path.exists():continue
                who=dict(fold=k,arm=arm,step=n)
                with np.load(path) as arr:
                    z=arr['object'].astype(complex);im=intensity(z)
                    power=abs(fft2(z))**2/896**4/np.mean(abs(z[W])**2)
                    stats=dict(**who,loss=float(arr['train_loss']),white_cv=im[W].std(),white=np.mean(abs(z[W])**2),
                              radius=896*arr['cutoff'].item(),band_rms=np.sqrt(power[band].sum()),
                              outer_rms=np.sqrt(power[(radii>=60)&(radii<82)].sum()))
                    gain=arr['gains'].astype(float)
                    norm=np.exp(np.log(gain[:16]).mean())
                    for j in [4,5,6]:
                        h=gain[ring==j]/norm
                        stats[f'gm{j}']=np.exp(np.log(h).mean())
                        stats[f'ratio{j}']=np.mean(gain[ring==j])/np.mean(gain[:16])
                        stats[f'sdlog{j}']=np.log(h).std()
                    for j in range(97):
                        gains.append(dict(**who,filename=led[j],ring=ring[j],gain=gain[j],relative=gain[j]/norm,offset=arr['offsets'][j]))
                strips=[]
                for name,(a,b,y) in zip(LABELS,EDGES):
                    curve=im[y-25:y+36,a:b].mean(axis=1)
                    i=25+np.argmax(curve[25:39])
                    j=i+1+np.argmin(curve[i+1:50])
                    strips.append(dict(halo=curve[i]-1,trough=1-curve[j],gap=j-i,local=curve[i]/curve[-10:].mean()-1))
                    stats[name]=curve[i]-1
                    curves.extend(dict(**who,feature=name,pixel=s,intensity=q) for s,q in zip(GRID,curve))
                stats.update(pd.DataFrame(strips).mean().to_dict())
                for ref,frame in LAYOUTS.items():
                    for f in frame.itertuples():
                        if f.axis=='S':continue
                        variants=[(0,1.)] if ref!='bf' or f.name.startswith('8') else [(0,1.),(-2,1.),(2,1.),(0,.97),(0,1.03)]
                        for shift,scale in variants:
                            metrics=bar_metrics(im,f,shift,scale)
                            measurements.append(dict(**who,registration=ref,shift=shift,scale=scale,**metrics))
                        if ref=='bf' and f.name.startswith('9'):
                            u,g,_=profile(im,f)
                            barcurves.extend(dict(**who,feature=f.name,period=s,intensity=q) for s,q in zip(u,g))
                images.append(stats)
    bars=pd.DataFrame(measurements)
    bars.to_csv(T/'bars.csv',index=False)
    pd.DataFrame(barcurves).to_csv(T/'bar_profiles.csv',index=False)
    pd.DataFrame(gains).to_csv(T/'gains.csv',index=False)
    pd.DataFrame(curves).to_csv(T/'profiles.csv',index=False)
    m=['fold','arm','step']
    key=bars.query('group==9 and registration=="bf" and shift==0 and scale==1')
    s=key.groupby(m)[['margin','gap_contrast','cosine','magnitude','phase_error','corr','pixelcorr']].mean().join(key.groupby(m)[['gaps','ordered']].sum())
    s=s.reset_index()
    out=pd.DataFrame(images).merge(s,on=m)
    out.to_csv(T/'object.csv',index=False)
    v=['halo','trough','gap','white_cv','band_rms','gm4','gm5','gm6','cosine','magnitude','corr','pixelcorr','margin','ordered','gaps','loss']
    b=out.groupby(['arm','step'])[v].mean()
    b.to_csv(T/'image_summary.csv')
    print(b.round(4).to_string())
    print(out.query('step==1000')[m+v].round(4).to_string(index=False))
    c=bars.query('group==9').groupby(['step','arm','registration','shift','scale'])[['margin','cosine','magnitude','phase_error','corr','pixelcorr','ordered','gaps']].mean()
    c.to_csv(T/'bar_sensitivity.csv')
if __name__=='__main__':collect()
