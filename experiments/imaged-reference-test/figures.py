"""Illustrate the optical argument and the separate empirical July checks."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent
T=R/'tables'
INK='#142D42'; BLUE='#1C679E'; TEAL='#00786E'; ORANGE='#B74821'; MUTED='#476072';LINE='#DDE6EC';ALT='#8D5A9F'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':MUTED,
 'xtick.color':MUTED,'ytick.color':MUTED,'axes.edgecolor':'#B8C9D3','axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.titlelocation':'left','axes.titleweight':'bold',
 'axes.titlepad':9,'axes.titlesize':11,'axes.titlecolor':INK,'xtick.major.size':3,'ytick.major.size':0,
 'axes.axisbelow':True,'lines.solid_capstyle':'round','svg.fonttype':'none'})
def setup(title,desc,h):
    f=plt.figure(figsize=(12,h))
    f.text(.05,1-.33/h,title,weight='bold',size=17)
    f.text(.05,1-.60/h,desc,color=MUTED,size=10)
    return f
def finish(f,name):
    f.savefig(R/(name+'.png'),dpi=170,facecolor='white')
    plt.close(f)
def wave():
    f=setup('What does the camera see when the direct beam is blocked?',
       'Idealized July geometry   /   One-dimensional amplitude gratings   /   Shared pupil radius of 25.5 cycles across the field',7.8)
    f.text(.055,.843,'Orders passed by the pupil',size=12,weight='bold')
    f.text(.56,.843,'Camera intensity',size=12,weight='bold')
    f.text(.95,.843,'Separate vertical scales',ha='right',size=9.5,color=MUTED)
    for j,(d,mode,text,col,key) in enumerate([(16.91,'Ring 2   ·   Bright field','41 fringes per field',BLUE,'Direct + 41'),
         (45.18,'Ring 5   ·   Dark field','Flat image',ORANGE,'41 only'),
         (45.18,'Ring 5   ·   Add a second grating','14 fringes per field',TEAL,'41 + 55')]):
        y=.64-j*.245
        ax=f.add_axes([.055,y,.399,.123])
        bx=f.add_axes([.56,y,.39,.123])
        f.text(.055,y+.147,mode,weight='bold',size=11.5,color=col)
        f.text(.56,y+.147,text,weight='bold',size=11.5,color=col)
        ax.axvspan(d-25.5,d+25.5,color=col,alpha=.115,lw=0)
        ax.axvline(d-25.5,color=col,lw=1.2)
        ax.axvline(d+25.5,color=col,lw=1.2)
        x=np.arange(896)/896
        u=np.zeros(len(x),complex)
        for q,amp in [(0,.6),(41,.10)]+([(55,.06)] if j==2 else []):
            on=abs(q-d)<25.5
            clr=col if on else '#9DA9B2'
            ax.plot([q,q],[0,amp],lw=3,c=clr)
            ax.scatter(q,amp,marker='o' if on else 'x',color=clr,s=38,zorder=6)
            label='Direct' if q==0 else str(q)
            if not on:label+=' blocked'
            ax.text(q if on else q+2,amp+.055,label,ha='center' if on else 'left',size=9.5,weight='bold',color=clr)
            if on:u+=amp*np.exp(2j*np.pi*q*x)
        ax.text(d,.43,'Passband',ha='center',color=col,size=9.5)
        ax.set(xlim=(-13,77),ylim=(0,.79),xticks=[0,10,20,30,40,50,60,70],yticks=[])
        v=(abs(u)**2).reshape(-1,4).mean(1)
        xx=(np.arange(224)+.375)/224
        bx.plot(xx,v,'-o',ms=2.3,color=col,lw=1.7)
        bx.set(xlim=(0,.2),ylim=(0,.53 if j==0 else .028),xticks=[0,.05,.10,.15,.20],yticks=[0,.2,.4] if j==0 else [0,.01,.02])
        bx.grid(axis='y',color=LINE)
        if j==2:
            ax.set_xlabel('Object frequency in cycles per field')
            bx.set_xlabel('Position across the first fifth of the field')
    f.text(.05,.045,'One isolated order has constant intensity. When two pass, the camera measures their difference in frequency. The negative orders are outside the pupil.',size=9.4,color=MUTED)
    f.text(.05,.019,'Calculated with an ideal hard pupil, 224 sensor pixels and four samples per pixel. These examples illustrate the optics using the July dimensions.',size=9.4,color=MUTED)
    finish(f,'interference')
def shifts():
    a=pd.read_csv(T/'survey.csv')
    pars=json.loads((T/'phase.json').read_text())
    f=setup('Where the measured bright-field spectra disagree with the model',
      'July chart   /   Each point is a separate 224 × 224 sensor crop   /   Offsets are in cycles across that crop',7.5)
    p=f.add_axes([.076,.185,.395,.625])
    q=f.add_axes([.596,.571,.36,.245])
    t=f.add_axes([.596,.157,.36,.245])
    p.set_title('Apparent displacement of the pupil relative to the LEDs',size=10.7,pad=15)
    for r,col in [(1,BLUE),(2,ORANGE)]:
        sub=a[(a.ring==r)&(a.x!=512)]
        p.scatter(sub.x,sub.y,s=9,c=INK)
        p.quiver(sub.x,sub.y,sub.dx,sub.dy,angles='xy',scale_units='xy',scale=.081,color=col,width=.0055,alpha=.87)
    p.add_patch(Rectangle((400,248),224,224,ec=TEAL,fc='none',lw=1.8,ls='--'))
    p.scatter(512,360,c=TEAL,marker='+',s=80,lw=1.8)
    p.text(512,226,'July test crop',ha='center',size=9,weight='bold',color=TEAL)
    p.set(xlim=(-25,1255),ylim=(1255,-25),xticks=[0,308,616,924,1232],yticks=[0,308,616,924,1232],xlabel='Sensor column',ylabel='Sensor row')
    p.set_aspect('equal');p.grid(color=LINE,alpha=.5)
    for ax,key,letter,coord,title in [(q,'x','x','Column','Horizontal shift vs. column'),(t,'y','y','Row','Vertical shift vs. row')]:
        ax.set_title(title)
        for r,col,marker in [(1,BLUE,'o'),(2,ORANGE,'s')]:
            sub=a[(a.ring==r)&(a.x!=512)]
            vals=sub.groupby(key)['d'+key].agg(['mean','min','max']).reset_index()
            ax.errorbar(vals[key]+(r-1.5)*25,vals['mean'],yerr=[vals['mean']-vals['min'],vals['max']-vals['mean']],fmt=marker,markersize=5,c=col,lw=1.4,capsize=3,label=f'Ring {r}')
        xx=np.arange(0,1233)
        ax.plot(xx,pars['center'][int(letter=='y')]+(xx-616)*pars['s'],ls='--',color=TEAL,lw=1.7,label='Training fit')
        ax.grid(axis='y',color=LINE);ax.axhline(0,color=MUTED,lw=.8)
        ax.set(xlim=(0,1232),ylim=(-13,11),ylabel='Cycles per field',xticks=[0,308,616,924,1232])
    q.legend(loc='upper left',frameon=False,fontsize=9.2)
    f.text(.05,.047,'Arrows show the estimated correction to the illumination frequency, enlarged for visibility. Error bars span the five crops at each coordinate.',size=9.4,color=MUTED)
    f.text(.05,.021,'The dashed fit uses only training LEDs and omits all windows intersecting the test crop. A common phase curvature can produce this pattern.',size=9.4,color=MUTED)
    finish(f,'alignment')
def flat():
    s=pd.read_csv(T/'propagation.csv').query('step==1000 and ring>=4')
    d=pd.read_csv(T/'by_distance.csv')
    z=np.load(T/'example.npz')
    f=setup('A uniform object can produce a signal at the crop border',
         'Constant transmission, fitted pupil, July angles   /   Simulation before gain or additive background',5.15)
    a=f.add_axes([.05,.157,.268,.596]);b=f.add_axes([.456,.19,.485,.549])
    a.set_title('Ring 4 example   ·   '+str(z['name'])[:-4],size=10)
    im=a.imshow(z['unit'],cmap='magma',norm=LogNorm(1e-8,1e-1),interpolation='nearest')
    a.set_xticks([]);a.set_yticks([])
    a.add_patch(Rectangle((31.5,31.5),160,160,ec='white',fc='none',ls=':',lw=.9))
    f.colorbar(im,cax=f.add_axes([.326,.164,.013,.58]))
    for r,clr in [(4,BLUE),(5,TEAL),(6,ORANGE)]:
        p=d[d.ring==r].groupby('dist').unit.median()
        b.semilogy(p.index,p.clip(lower=1e-11),lw=1.8,color=clr,label='Ring '+str(r))
    b.grid(axis='y',color=LINE)
    b.legend(frameon=False,loc='upper right',ncol=3,fontsize=9)
    b.set_title('Median predicted dark-field intensity',size=10.5)
    b.set_xlabel('Distance from the crop boundary (sensor pixels)')
    b.set_ylabel('Fraction of on-axis transmission')
    b.set_xlim(0,111);b.set_ylim(1e-10,.1)
    f.text(.05,.025,'The fractional illumination tilt creates a seam when a finite field is repeated. The dashed box marks the central 160 × 160 pixels.',size=9.4,color=MUTED)
    finish(f,'uniform')
if __name__=='__main__':wave();shifts();flat()
