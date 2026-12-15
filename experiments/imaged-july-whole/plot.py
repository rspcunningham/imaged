"""Render the actual July arrays on common chart coordinates."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

D=Path(__file__).resolve().parent
OUT=D.parent
names=['Centre LED','Original solver','Network alone','Network + GD']
colors=['#20394b','#b64620','#21659c','#00796d']
X0,Y0=396,76
# Sensor pixel boundaries. These use identical positions in all four arrays.
rect=(452,94,692,419)
white=(504,410,549,426)
dx=1.12/2.7

def crop(a,box):
    x,y,r,b=box
    k=a.shape[0]//360
    assert a.shape==(360*k,360*k) and k in (1,4)
    return a[(y-Y0)*k:(b-Y0)*k,(x-X0)*k:(r-X0)*k]

def values(n):
    raw=np.load(D/'observations.npy',mmap_mode='r')[0].astype(float)
    net=np.load(D/'network.npy').astype(float)**2
    def fit(name):
        z=np.load(D/name/f'{n:04d}.npz')
        assert abs(z['train_loss']/z['check_loss']-1)<.0001
        return abs(z['object'].astype(complex))**2
    data=[raw,fit('original'),net,fit('network_gd')]
    ref=[crop(a,white).mean() for a in data]
    out=[crop(a,rect)/w for a,w in zip(data,ref)]
    for k,a,w in zip(names,out,ref):
        print(n,k,'white %.5f, clipped above 1.3 %.3f%%, max ratio %.3f'%(w,100*(a>1.3).mean(),a.max()))
        assert np.isfinite(a).all()
    return out

def figure(n,wide=False,grid=False):
    arr=values(n)
    cols=2 if grid else 4
    rows=4//cols
    panel,ph,gap,margin=336,455,16,20
    top=65
    bottom=16
    width=cols*panel+(cols-1)*gap+2*margin
    height=(ph+top)*rows+bottom
    f=plt.figure(figsize=(width/96,height/96),dpi=96,facecolor='white')
    desc=['Single exposure',f'{n:,} updates','One pass, frozen weights',f'{n:,} updates from network']
    def label(x,y,s,c,pt,bold=False):
        f.text(x/width,1-y/height,s,va='top',fontsize=pt,fontweight='bold' if bold else 'normal',family='DejaVu Sans',color=c)
    for i,a in enumerate(arr):
        x,y=margin+(i%cols)*(panel+gap),(i//cols)*(ph+top)
        label(x,y+12,names[i],colors[i],15,True)
        label(x,y+39,desc[i],'#4c6474',10.5)
        ax=f.add_axes([x/width,1-(y+top+ph)/height,panel/width,ph/height])
        ax.set_axis_off()
        ax.imshow(np.sqrt(a.clip(min=0)) if wide else a,extent=(0,240,325,0),origin='upper',
                  cmap='gray',vmin=0,vmax=2.4 if wide else 1.3,aspect='equal',
                  interpolation='bilinear' if i==0 else 'hanning',interpolation_stage='data')
        centre=22
        length=10/dx
        bar=Line2D([centre-length/2,centre+length/2],[319,319],color='#111111',
                    linewidth=3,solid_capstyle='butt')
        bar.set_path_effects([pe.Stroke(linewidth=5,foreground='white',capstyle='projecting'),pe.Normal()])
        ax.add_line(bar)
        text=ax.text(centre,314.9,'10 µm',fontsize=10,color='#101010',va='bottom',ha='center',weight='medium')
        text.set_path_effects([pe.withStroke(linewidth=2.7,foreground='white')])
        ax.set(xlim=(0,240),ylim=(325,0))
    key='July-bars-'+str(n)+('-range' if wide else '')+('-grid' if grid else '')
    f.savefig(OUT/(key+'.png'),dpi=96)
    if not grid:
        f.savefig(OUT/(key+'-large.png'),dpi=96*960/336)
    plt.close(f)
if __name__=='__main__':
    for n in map(int,sys.argv[1:]):
        figure(n)
        if n:figure(n,wide=True)
