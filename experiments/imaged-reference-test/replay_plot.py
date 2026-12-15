"""Compare object intensities, edge profiles and held-view losses on common scales."""
from figures import *
J=R.parent/'imaged-july-comparison'
sys.path.insert(0,str(J))
from assess import profile,W,EDGES
arms=['standard','plus','minus']
labels=['Original phase','Measured tilt + curvature','Reversed sign']
colors=[BLUE,TEAL,ORANGE]
def data(k=0):
    suf='' if k==0 else f'_fold{k}'
    return pd.read_csv(T/f'replay{suf}.csv').query('step==200').set_index('arm')
def comparison():
    df=data()
    f=setup('Changing only the starting phase changes the recovered edges',
       'July USAF chart   /   First angular split   /   200 updates   /   Common intensity scale from 0 to 1.8 times the white patch mean',9.0)
    axes=[]
    for j,name in enumerate(['Upper strip','Lower right strip','Lower left strip']):
        ax=f.add_axes([.063+j*.312,.115,.267,.244])
        ax.grid(axis='y',color=LINE)
        ax.axhline(1,color='#8096A9',ls='--',lw=1.1)
        ax.axvline(0,ls=':',color='#8096A9',lw=1.15)
        ax.set_xlim(-16,32);ax.set_ylim(0,1.80)
        ax.set_yticks([0,.5,1,1.5]);ax.set_xticks([-10,0,10,20,30])
        ax.set_title(name,size=11.5)
        ax.set_xlabel('Object pixels from edge')
        if j==0: ax.set_ylabel('Intensity relative to white',labelpad=3)
        axes.append(ax)
    for i,(a,label,color) in enumerate(zip(arms,labels,colors)):
        p=J/'results'/'fold0'/'SN' if a=='standard' else R/'states'/a
        z=np.load(p/'0200.npz')['object']
        im=abs(z.astype(complex))**2
        im=im/im[W].mean()
        b=f.add_axes([.047+i*.312,.467,.29,.378])
        b.imshow(im,cmap='gray',vmin=0,vmax=1.8,interpolation='lanczos')
        b.set_xlim(162,720);b.set_ylim(647,101)
        b.axis('off')
        b.set_title(label,color=color,size=12,pad=8)
        for x0,x1,y in EDGES:
            b.plot([x0,x1],[y+25,y+25],c='#fac44d',lw=1.75)
        b.text(0,-.079,f'Average overshoot   {df.loc[a,"halo"]:.1%}',color=color,size=10.6,weight='bold',transform=b.transAxes)
        for ax,curve in zip(axes,profile(z)):
            ax.plot(np.arange(-25,36),curve,lw=2,color=color)
            peak=curve[25:39].argmax()
            ax.plot(peak,curve[25+peak],marker='o',ms=5.5,mec='white',mew=.6,color=color)
    f.text(.047,.025,'Gold marks show the width of each strip, 25 pixels past the edge. Overshoot averages the three individual peaks. Dots mark the peaks in the original 0–13 pixel window.',color=MUTED,size=9.15)
    finish(f,'replay')
if __name__=='__main__':comparison()
