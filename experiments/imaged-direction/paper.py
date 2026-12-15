"""Shared plotting utilities."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle
import matplotlib.patheffects as effects
from pairs import pair,H,O,D
P=D.parent
PRE=D/'reference' if (D/'reference').exists() else P/'imaged-local-views'
ink='#102e43';muted='#49667a';gray='#d9e3e9';orange='#a44015';teal='#007568';blue='#245794'
names={'ref':'Reference','cnn':'CNN','pixel':'Pixel transformer','point':'1×1 control','local':'3×3 per capture','alt':'Alternating'}
colors=dict(ref=muted,cnn='#475664',pixel='#705498',point=blue,local='#a45021',alt=teal)
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
 'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.axisbelow':True})
def make(w,h):return plt.figure(figsize=(w/96,h/96),dpi=96,facecolor='white')
def text(f,x,y,s,size=12,color=ink,bold=False,ha='left'):
    w,h=f.get_size_inches()*96
    f.text(x/w,1-y/h,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=ha,va='top')
def pane(f,x,y,w,h):
    fw,fh=f.get_size_inches()*96;return f.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])
def rule(f,x,y,w,h,c=gray):
    fw,fh=f.get_size_inches()*96;f.add_artist(Rectangle((x/fw,1-(y+h)/fh),w/fw,h/fh,facecolor=c,edgecolor='none'))
def panel(f,x,y,w,z,hi,lo=0,interp='nearest',cmap='gray'):
    a=pane(f,x,y,w,w*z.shape[0]/z.shape[1])
    a.imshow(z,vmin=lo,vmax=hi,cmap=cmap,interpolation=interp,interpolation_stage='data',aspect='equal',extent=[0,z.shape[1],z.shape[0],0])
    a.set_xlim(0,z.shape[1]);a.set_ylim(z.shape[0],0);a.set_axis_off()
    return a
def save(f,name,hi=1):
    f.savefig(O/(name+'.png'),dpi=96)
    if hi>1:f.savefig(O/(name+'-full.png'),dpi=96*hi)
    plt.close(f)

def experiment():
    v,k,t,s=pair(100000,n=36)
    fig=make(1410,761)
    text(fig,25,17,'Identical images, different objects',19,ink,True)
    text(fig,25,58,'Each row has the same 97 camera images and the same set of light positions. The assignment of images to directions changes.',12.4,muted)
    a,b,c,d=113,451,809,1124
    for x,title in [(a,'One shared capture'),(b,'Assigned light'),(c,'True object'),(d,'Fine component')]:
        text(fig,x,111,title,13.3,ink,True)
    candidates=np.where(s['hot']&(v.std((1,2))>1e-4))[0]
    i=candidates[np.argmax(np.linalg.norm(k[0,candidates]-k[1,candidates],axis=1))]
    for j,col in [(0,blue),(1,teal)]:
        y=155+j*259
        text(fig,29,y+93,'AB'[j],26,col,True)
        panel(fig,a,y,231,v[i],v[i].max(),v[i].min(),'nearest')
        ax=pane(fig,b,y,231,231)
        ax.axvline(0,c=gray,lw=.8); ax.axhline(0,c=gray,lw=.8)
        radius=np.linalg.norm(k[j,i])
        ax.add_patch(Circle((0,0),radius,edgecolor=col,facecolor='none',lw=1.25,ls='--',alpha=.5))
        ax.scatter(*k[j].T,s=16,c='#b5c4ce',zorder=2)
        ax.scatter(*k[j,i],s=145,c=col,zorder=4,edgecolors='white',lw=1.3)
        ax.plot([0,k[j,i,0]],[0,k[j,i,1]],c=col,lw=2)
        ax.set_xlim(-.30,.30);ax.set_ylim(.30,-.30);ax.set_axis_off();ax.set_aspect(1)
        panel(fig,c,y,231,t[j],.98,.08,interp='bilinear')
        u=np.arange(t.shape[1])*2*np.pi/(4*H)
        q=s['high'][j]; p=s['phases']
        z=s['detail_amp']*np.cos(u[None,:]*q[0]+u[:,None]*q[1]+p[j]+p[2])
        panel(fig,d,y,231,z,.14,-.14,'bilinear','RdBu_r')
        for x in (381,732,1049):text(fig,x,y+88,'→' if x!=1049 else '›',21,muted,True)
    rule(fig,25,660,1357,1)
    text(fig,25,682,'The highlighted light changes direction and keeps the same distance from the centre. Blue and red show the fine pattern added to the shared background.',11.3,muted)
    text(fig,25,713,'The camera panel is contrast-stretched for visibility. Both rows use the same display limits. The objects come from the first held-out pair.',11.3,muted)
    save(fig,'Pairs')
if __name__=='__main__':experiment()
