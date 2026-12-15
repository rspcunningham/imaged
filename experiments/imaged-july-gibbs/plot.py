from gibbs import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
NAVY='#152E43';INK='#29445A'; BLUE='#1F6494';ORANGE='#BD481B';TEAL='#007A69';GRAY='#4A6475';LINE='#DFE7EC';PURPLE='#765192'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':NAVY,'axes.labelcolor':INK,
 'xtick.color':GRAY,'ytick.color':GRAY,'axes.edgecolor':'#ADBFCC','axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.titlelocation':'left','axes.titleweight':'bold',
 'axes.titlepad':12,'axes.titlesize':12.5,'axes.titlecolor':NAVY,'xtick.major.size':3,'ytick.major.size':0,
 'axes.axisbelow':True,'lines.solid_capstyle':'round','svg.fonttype':'none','legend.frameon':False})
data=pd.read_csv(T/'profiles.csv')
projected=pd.read_csv(T/'reprojected_profiles.csv')
def average(df,source,step,align=True,edge=None):
    a=df[(df.source==source)&(df.step==step)]
    if edge is not None:a=a[a.edge==edge]
    v=a.pivot(index=['edge','fold'],columns='x',values='intensity').to_numpy()
    assert len(v)==(4 if edge is not None else 12)
    if not align:return X,v.mean(0)
    u=np.arange(-15,23)
    anchor=25+np.argmax(v[:,25:39],axis=1)
    return u,v[np.arange(len(v))[:,None],anchor[:,None]+u].mean(0)
def save(f,name):
    f.savefig(R/(name+'.png'),dpi=174)
    f.savefig(R/(name+'.svg'))
    plt.close(f)
def main():
    f=plt.figure(figsize=(12,6.45),facecolor='white')
    f.text(.045,.94,'How much of the July halo does a hard aperture predict?',size=18,weight='bold')
    f.text(.045,.887,'Three features   /   Four angular splits   /   Same LED positions and fitted pupil radii   /   White intensity = 1',size=10.8,color=GRAY)
    a=f.add_axes([.075,.22,.467,.495]);b=f.add_axes([.65,.22,.287,.495])
    a.set_title('Edge shape, aligned at each crest')
    b.set_title('Overshoot during fitting')
    a.set_ylabel('Intensity relative to white')
    a.set_xlabel('Object pixels from the crest')
    a.set_yticks([0,.25,.5,.75,1,1.25,1.5,1.75]);a.set_ylim(0,1.87);a.set_xlim(-15,22)
    a.grid(axis='y',color=LINE)
    a.axhline(1,color='#7F94A4',ls='--',lw=1.1);a.axvline(0,color='#869AA9',ls=':',lw=1.2)
    labels=[('Union',1000,'Ideal target through July aperture',TEAL),('July',200,'July at 200 updates',BLUE),('July',1000,'July at 1,000 updates',ORANGE)]
    for key,n,label,c in labels:
        x,y=average(data,key,n)
        a.plot(x,y,color=c,lw=2.55,label=label)
        a.plot(0,y[x==0][0],marker='o',mec='white',ms=7,color=c)
    f.legend(loc='center',bbox_to_anchor=(.49,.813),ncol=3,fontsize=10.4,columnspacing=2.6)
    stats=pd.read_csv(T/'summary.csv')
    for key,c in [('July',ORANGE),('Union',TEAL)]:
        v=stats[stats.source==key]
        b.plot(v.step,v.peak,color=c,lw=2.3,zorder=2)
        for row in v.itertuples():
            col=BLUE if key=='July' and row.step==200 else c
            b.plot(row.step,row.peak,'o',ms=8,markeredgecolor='white',color=col,zorder=3)
            b.annotate(f'{row.peak:.1%}',(row.step,row.peak),xytext=(0,11 if key=='July' else -18),textcoords='offset points',ha='center',color=col,weight='bold',size=10.4)
    b.set_ylim(0,.86);b.set_xlim(65,1130);b.grid(axis='y',color=LINE)
    b.set_xticks([200,500,1000],['200','500','1,000'])
    b.set_ylabel('Peak above white');b.set_xlabel('Updates')
    b.yaxis.set_major_formatter(PercentFormatter(1,0))
    f.text(.045,.083,'Each ideal feature is a sharp, opaque square or a three-bar target. The calculation retains all complex field coefficients inside the 97 pupil disks.',size=9.6,color=GRAY)
    f.text(.045,.043,'Profiles are shifted horizontally to compare shape. The peak-to-trough gap averages 5.7 pixels in the ideal target and 10.1 in the late July fit.',size=9.6,color=GRAY)
    save(f,'comparison')
    f=plt.figure(figsize=(12,5.6),facecolor='white')
    f.text(.045,.928,'The amplitude of the ring depends on the feature',weight='bold',size=17.8)
    f.text(.045,.864,'Four-split means with the original strip positions   /   Group and element labels follow the USAF chart',color=GRAY)
    for j,title in enumerate(['Square','Group 8, element 1','Group 8, element 6']):
        a=f.add_axes([.075+.312*j,.245,.268,.419])
        a.set_title(title,size=11.6)
        a.axhline(1,color='#8298A5',lw=1.2,ls='--')
        a.axvline(0,color='#8298A5',lw=1.2,ls=':')
        a.grid(axis='y',color=LINE)
        for key,n,label,c in labels:
            x,y=average(data,key,n,False,j);a.plot(x,y,lw=2.2,label=label,c=c)
        if j==0:a.set_ylabel('Intensity relative to white')
        if j==1:f.legend(*a.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.49,.783),ncol=3,fontsize=10.4)
        a.set_xlim(-14,32);a.set_ylim(0,2.1);a.set_yticks([0,.5,1,1.5,2]);a.set_xlabel('Pixels from nominal edge')
    f.text(.045,.083,'The black-to-white boundary of each ideal target is at zero. The real chart uses the earlier integer edge markers, so horizontal registration is approximate.',size=9.5,color=GRAY)
    f.text(.045,.042,'The displayed curves average across splits before plotting. The primary statistics measure each peak before averaging across splits and features.',size=9.5,color=GRAY)
    save(f,'features')
if __name__=='__main__':main()
