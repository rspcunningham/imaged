from analyze import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
ink='#112E45';muted='#465F72';blue='#255F99';teal='#007B70';red='#BD4121';gray='#dce6ee';gold='#ffb718'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'ytick.color':muted,'xtick.color':muted,
     'axes.labelpad':7,'font.size':10,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
     'axes.spines.bottom':False,'axes.axisbelow':True,'grid.color':gray,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':6,'ytick.major.pad':6})
def head(f,a,b):
    f.text(.037,.955,a,size=18,weight='bold',va='top')
    f.text(.037,.878,b,size=10.5,color=muted,va='top')
def save(f,name):
    f.savefig(D/f'{name}.png',dpi=175,facecolor='white')
    if len(sys.argv)>1:f.savefig(Path(sys.argv[1])/f'{name}.png',dpi=85,facecolor='white')
    plt.close(f)
def mark(a,crop=True):
    if crop:
        a.add_patch(Rectangle((400,248),224,224,lw=1.5,ec=gold,fill=False,path_effects=[pe.Stroke(linewidth=2.9,foreground='#34200f'),pe.Normal()]))
    a.set(xlim=(0,1232),ylim=(1232,0))
    a.set_xticks([]);a.set_yticks([])
def bar(f,im,x,w,vals,labels,title):
    ax=f.add_axes([x,.164,w,.019])
    b=f.colorbar(im,cax=ax,orientation='horizontal')
    b.set_ticks(vals,labels=labels);b.outline.set_visible(False)
    b.ax.tick_params(labelsize=9,pad=3)
    f.text(x+w/2,.202,title,ha='center',color=muted,size=9.8)
def field(path):
    data=np.load(path/'fields.npz')
    f=plt.figure(figsize=(12.2,7.13))
    head(f,'The brighter illumination changes across the sensor','July 28   /   Opposite illuminations on ring 4   /   24 ms each   /   Gold box shows the 224 × 224 reconstruction crop')
    panes=[]
    for left,label in zip([.038,.357,.676],['A    LED 04-03','B    LED 04-15','C    Measured brightness ratio']):
        f.text(left,.786,label,weight='bold',size=12)
        panes.append(f.add_axes([left,.256,.287,.287*12.2/7.13]))
    extent=[0,1232,1232,0]
    for ax,n in zip(panes,['04-03','04-15']):
        v=gaussian_filter(data[n],1.7)
        im=ax.imshow(np.arcsinh(v/2),extent=extent,cmap='gray',vmin=0,vmax=np.arcsinh(470/2),interpolation='antialiased')
        mark(ax)
    tab=LinearSegmentedColormap.from_list('scale',['#16456c','#2085b0','#edf3f3','#d66c3f','#90251b'])
    pick=lambda k:raw[r.led.values==k][0]
    a=panes[2]
    h=pick('04-15')/pick('04-03')
    assert (h>0).all()
    c=a.imshow(np.log2(h),cmap=tab,extent=extent,interpolation='nearest',vmin=-3,vmax=3)
    line=a.contour(X,Y,rho[r.led=='04-15'][0]-rho[r.led=='04-03'][0],levels=[0],colors=ink,linewidths=1.6,linestyles='dashed')
    mark(a)
    k=[0,4,12,40,140,470]
    bar(f,im,.065,.549,np.arcsinh(np.array(k)/2),k,'Dark-subtracted green signal in sensor counts, common nonlinear display scale')
    bar(f,c,.682,.273,[-3,-1,0,1,3],['≤⅛','½','1','2','≥8'],'LED 15 ÷ LED 03, in 28 × 28 tiles')
    f.text(.037,.045,'The dashed line predicts where the two illuminations are equally far from the pupil center, using only bright-field measurements.',size=10.05,color=muted)
    save(f,'opposite')
    f,axs=plt.subplots(4,6,figsize=(12,9.3))
    f.subplots_adjust(left=.035,right=.965,top=.865,bottom=.06,wspace=.02,hspace=.02)
    f.text(.035,.97,'All 24 ring 4 source frames',weight='bold',size=18,va='top')
    f.text(.035,.916,'Gold marks the reconstruction crop. The cyan contours show where the predicted direct beam reaches the pupil edge.',color=muted)
    for i,a in enumerate(axs.ravel()):
        tag=f'04-{i:02}'
        im=a.imshow(np.arcsinh(gaussian_filter(data[tag],1.7)/2),extent=extent,cmap='gray',vmin=0,vmax=np.arcsinh(470/2))
        dd=rho[r.led==tag][0]
        if dd.min()<25.5:a.contour(X,Y,dd,levels=[25.5],colors='#00e5e6',linewidths=1.1)
        a.text(.035,.955,f'{i:02}',transform=a.transAxes,va='top',size=9,color='white',bbox=dict(facecolor='#08263b',edgecolor='none',alpha=.85,pad=2))
        mark(a)
    f.text(.035,.022,'Same dark reference, exposure and display scale throughout. The field shift comes from rings 1 and 2. The pupil radius is 25.5 bins.',size=10,color=muted)
    save(f,'ring4')
def test():
    f=plt.figure(figsize=(12,5.65))
    head(f,'Where the fitted gain ratio comes from','Ring 4   /   Fixed object and pupil from the geometry-only fit on split 0   /   One gain and constant background refit per image')
    a=f.add_axes([.071,.245,.373,.455]);b=f.add_axes([.568,.245,.381,.455])
    f.text(.037,.785,'A    Contrast under LED 15 relative to LED 03',size=11.3,weight='bold')
    f.text(.525,.785,'B    Gains across the entire ring',size=11.3,weight='bold')
    s=pd.read_csv(T/'shift.csv').query('model=="geometry"')
    h=s.query('setting=="fixed"').set_index('i')
    v=[h.measured_sd[15]/h.measured_sd[3]]
    for tag in ['fixed','measured','ring1']:
        w=s[s.setting==tag].set_index('i')
        v.append(w.predicted_sd[15]/w.predicted_sd[3])
    a.grid(axis='y')
    a.bar(np.arange(4),v,color=[ink,red,teal,blue],width=.64)
    a.axhline(1,color=muted,ls='--',lw=1)
    for i,value in enumerate(v):a.text(i,value+.115,f'{value:.2f}×',ha='center',weight='bold',size=10)
    a.set_xticks(range(4),['Camera','Model\nno shift','Ring 2\nshift','Ring 1\nshift'])
    a.set_ylim(0,4.5);a.set_yticks([0,1,2,3,4]);a.set_ylabel('Ratio of pixel standard deviations')
    b.set_yscale('log');b.set_ylim(.08,9);b.set_yticks([.1,.25,.5,1,2,5],['0.1','0.25','0.5','1','2','5']);b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.set_xlim(-.5,23.5);b.set_xticks([0,3,6,9,12,15,18,21,23])
    b.set_xlabel('LED number');b.set_ylabel('Gain relative to bright-field');b.grid(axis='y')
    for led in [3,15]:
        b.axvspan(led-.5,led+.5,color='#f5efd9',zorder=-1)
    handles=[]
    for tag,label,col,sty in [('fixed','No shift',red,'-'),('measured','Ring 2 shift',teal,'-'),('ring1','Ring 1 shift',blue,'--')]:
        w=s[s.setting==tag]
        handles+=b.plot(w.i,w.gain,color=col,ls=sty,lw=1.65,marker='o',ms=3.4,label=label)
    b.legend(handles=handles,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.145),columnspacing=1.25,fontsize=9.25,handlelength=1.3,handletextpad=.5,frameon=False)
    f.text(.037,.082,'Panel A uses model contrast before gain or background. Panel B shows the best gain for each frozen prediction, including all 24 views.',size=9.8,color=muted)
    f.text(.037,.037,'Both measured shifts reduce gain variation. Average ring 4 pixel loss rises by 20% with the ring 2 shift and 22% with the ring 1 shift.',size=9.8,weight='bold')
    save(f,'shift')
if __name__=='__main__':
    if len(sys.argv)>1 and (Path(sys.argv[1])/'fields.npz').exists():field(Path(sys.argv[1]))
    test()
