"""Matched settings. Count ideal support at a fixed spatial frequency. No model fits."""
from pathlib import Path
import numpy as np,json
p=Path(__file__).resolve().parent.parent
pitch=next(o["pitch"] for o in json.loads((p/'imaged-inverse-demo/chart.json').read_text())["bars"] if o["group"]==9 and o["element"]==3)
s=np.load(p/'imaged-local-views/prior/setups.npy')
cut=s[:,0]; k=s[:,4:].reshape(-1,97,2)
rad=np.linalg.norm(k,axis=-1)
assert not rad[:,0].any()
n=96
g=np.random.default_rng(97012)
az=g.uniform(-np.pi,np.pi,(len(s),n))
direct=np.stack([np.cos(az),np.sin(az)],axis=-1)
def place(r):
    pos=k.copy()
    pos[:,1:]=r[:,:,None]*direct
    return pos
circler=rad.max(axis=1,keepdims=True)*np.sqrt(g.random((len(s),n)))
sets=[k,place(rad[:,1:]),place(circler)]
tau=4/pitch
dirs=np.linspace(0,2*np.pi,72,endpoint=False)
qs=tau*np.stack([np.cos(dirs),np.sin(dirs)],axis=-1)
def stats(pos):
    rr=(pos**2).sum(2)
    count=(rr<=cut[:,None]**2).sum(1)
    coverage=np.zeros((len(s),len(dirs)),int)
    for t in range(0,len(s),128):
        dist=rr[t:t+128,:,None]+tau**2+2*(pos[t:t+128]@qs.T)
        coverage[t:t+128]=(dist<=cut[t:t+128,None,None]**2).sum(1)
    least=coverage.min(1)
    print('mean on-axis count',count.mean(),'mean at target',coverage.mean(),'median at target',np.median(coverage),'zero fraction',np.mean(coverage==0),'any missing direction',np.mean(least==0),'axis average',coverage[:,::18].mean())
    return coverage
if __name__=='__main__':
    print('target',tau)
    scores=np.stack([stats(x) for x in sets],axis=-1)
    import sys
    sys.path.insert(0,str(p/'imaged-direction'))
    from pairs import setup_pair,H
    pair=setup_pair(0)['k'][0].astype(float)/H
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    fig=plt.figure(figsize=(13.8,4.8),dpi=110)
    ink='#122e45'; muted='#476477'
    fig.text(.022,.919,'Where the measurements come from',fontsize=19,weight='bold',color=ink)
    fig.text(.022,.85,'Each dot is one illumination direction. Each panel contains 97 lights, including the centre.',fontsize=12.3,color=muted)
    for j,(xs,title,col,desc) in enumerate(zip([k[0],pair,sets[1][0],sets[2][0]],['Ordinary training','Special pairs','Random angles','Random disk'],[ink,'#7c5394','#176894','#007660'],['Rotated, jittered rings','Reflections built in','Same radii as ordinary','Uniform over area'])):
        c=.132+j*.245
        ax=fig.add_axes([c-.103,.15,.206,.59])
        for r in [.1,.2]:
            ax.add_patch(plt.Circle((0,0),r,linewidth=.8,linestyle=':',facecolor='none',edgecolor='#cad7e1'))
        ax.axhline(0,color='#e3e9ef',zorder=0,lw=.9)
        ax.axvline(0,color='#e3e9ef',zorder=0,lw=.9)
        ax.scatter(*xs.T,s=21,color=col,edgecolors='white',linewidths=.42)
        ax.set_xlim(-.29,.29);ax.set_ylim(-.29,.29)
        ax.set_aspect('equal')
        ax.axis('off')
        fig.text(c,.756,title,ha='center',color=col,fontsize=13,weight='bold')
        fig.text(c,.12,desc,ha='center',color=muted,fontsize=11.6)
    fig.text(.022,.03,'The last two layouts are proposed controls. All panels use the same scale in space. The dotted circles mark 0.1 and 0.2 cycles per camera pixel.',color=muted,fontsize=10.6)
    fig.savefig(p/'imaged-sampling-audit'/'layouts.png')
