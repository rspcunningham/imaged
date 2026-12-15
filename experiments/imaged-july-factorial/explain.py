"""Visual explanation of the illumination coordinates and diagnostic ablations."""
from plots import *
from matplotlib.patches import Circle
from matplotlib.ticker import FixedLocator
def wavefront():
    f=plt.figure(figsize=(12.7,5.25))
    f.text(.039,.946,'What the alignment switch changes',size=18,weight='bold',va='top')
    f.text(.039,.844,'Each arrow is an angular correction at one location in the crop. The same correction applies to every LED.',size=11,color=muted)
    init=json.loads((D/'inputs/fold0/seed.json').read_text())
    dx,dy,c=[init[t] for t in ['dx','dy','curve']]
    q=np.linspace(-.4,.4,5)
    u,v=np.meshgrid(q,q)
    for j,(label,subtitle) in enumerate([('Shared tilt',f'Center shift   ({dx:.1f}, {dy:.1f}) bins'),('Curvature',f'Change across the width   {c:.1f} bins'),('Combined correction','Tilt plus a position-dependent shift')]):
        left=.044+j*.332
        a=f.add_axes([left,.217,.235,.48])
        a.set(aspect='equal',xlim=(-.58,.58),ylim=(.58,-.58))
        a.add_patch(Rectangle((-.5,-.5),1,1,fc='#f0f5f8',ec=grid,lw=.9))
        a.axis('off')
        x=np.zeros_like(u);y=x.copy()
        if j!=1:x+=dx;y+=dy
        if j!=0:x+=c*u;y+=c*v
        a.scatter(u,v,s=8,c=gray,zorder=3)
        a.quiver(u,v,x,y,angles='xy',scale_units='xy',scale=44,headlength=3.1,headaxislength=3.1,headwidth=3.1,color=[blue,red,teal][j],width=.009,pivot='tail',minshaft=.8,zorder=4)
        f.text(left+.1175,.738,label,size=12.6,weight='bold',ha='center')
        f.text(left+.1175,.17,subtitle,size=10.4,color=muted,ha='center')
    for x,sign in [(.33,'+'),(.66,'=')]:
        f.text(x,.46,sign,weight='bold',size=20,color=gray,ha='center',va='center')
    f.text(.039,.057,'Split 0 initialization from bright-field training data. A bin is one cycle across the crop. The arrows show angular corrections in frequency space.',color=muted,size=10.2)
    save(f,'alignment_map')
def arm_path(k,label):
    root=D if label in ['A','B'] else D/'separation'
    return root/'fits'/f'fold{k}'/label/'0200.npz'
def detail(ks):
    d=pd.read_csv(T/'alignment_decomposition.csv')
    d=d[d.fold.isin(ks)]
    f=plt.figure(figsize=(13.7,7.7))
    title='Across four splits' if len(ks)==4 else f'Across {len(ks)} splits'
    f.text(.036,.97,'Which part of alignment straightens the bars?',va='top',weight='bold',size=18)
    f.text(.036,.899,'Point source and free gains    /    200 updates    /    Images show split 0    /    Scores summarize all four angular splits',color=muted,size=10.8)
    tags=['B','curve','tilt','seed','zero','A']
    labels=['Base','Curvature only','Tilt only','Seed only','Zero start','Full alignment']
    for i,(tag,name) in enumerate(zip(tags,labels)):
        x=.037+.156*i
        f.text(x,.823,name,weight='bold',size=11.9)
        im=intensity(np.load(arm_path(0,tag))['object'])
        show(f.add_axes([x,.492,.143,.307]),im[113:324,544:718])
        a=f.add_axes([x,.36,.143,.106])
        show(a,im[250:310,587:699])
        sub=d[d.arm==tag]
        for j,(key,fmt) in enumerate([('bend_rms','{:.2f} px'),('stripe_fit','{:.0%}'),('fine_gaps','{:.0f} / 16'),('halo','{:.1%}')]):
            y=.309-.044*j
            lbl=['Wander','Stripe fit','9.3 gaps','Rim'][j]
            f.text(x,y,lbl,size=9.7,color=muted)
            f.text(x+.136,y,fmt.format(sub[key].sum() if key=="fine_gaps" else sub[key].mean()),size=10.6,color=[teal,blue,ink,red][j],weight='bold',ha='right')
    f.text(.036,.091,'The lower row enlarges group 9.3. Wander measures the variation of the stripe position along each bar after subtracting its best straight line.',color=muted,size=10.1)
    f.text(.036,.046,'Seed only initializes pixel phase with the estimated wavefront. Zero start fits all three coefficients starting from a flat wavefront.',color=muted,size=10.1)
    save(f,'alignment')
def trajectory(ks):
    d=pd.read_csv(T/'straight_by_run.csv')
    d=d[(d.registration=='bf')&d.arm.isin(order)&d.fold.isin(ks)&(d.region==9.3)]
    h=d.merge(scores[['arm','fold','step','halo','fine_gaps']],on=['arm','fold','step'])
    h['alignment']=h.arm.str.contains('A')
    f=plt.figure(figsize=(12.5,5.7))
    f.text(.037,.97,'Bar shape and halo size follow different trajectories',va='top',weight='bold',size=17.4)
    f.text(.037,.882,'July   /   Finest bars, group 9.3   /   Curves average over all gain and source choices and four angular splits',size=10.5,color=muted)
    for i,(key,label) in enumerate([('bend_rms','Wander in pixels'),('stripe_fit','Stripe fit'),('fine_gaps','Gaps out of four'),('halo','Edge overshoot')]):
        a=f.add_axes([.069+.243*i,.245,.183,.409])
        f.text(.069+.243*i,.715,label,weight='bold',size=11.8)
        for on,col in [(False,red),(True,teal)]:
            z=h[h.alignment==on].groupby(['fold','step'])[key].mean().unstack()
            g=z.mean()
            a.plot(g.index,g,color=col,lw=2.5,marker='o',ms=6)
            a.fill_between(g.index,z.min().values,z.max().values,color=col,alpha=.095)
        a.set_ylim(bottom=0)
        if key=='fine_gaps':a.set_ylim(0,4.15)
        a.grid(axis='y')
        a.set_xticks([200,500,1000],['200','500','1,000'])
        a.set_xlabel('Updates')
        if key in ['stripe_fit','halo']:a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    f.legend(handles=[Line2D([],[],lw=2.6,color=co,label=name) for co,name in [(teal,'Explicit alignment'),(red,'Free pixel phase')]],loc='upper left',bbox_to_anchor=(.032,.86),frameon=False,ncol=2)
    f.text(.037,.075,'Shading shows the range across angular splits. Stripe fit accepts any phase at the known pitch. Gap counts require the bright gaps in the expected places.',size=9.6,color=muted)
    f.text(.037,.033,'Wander measures deviations of the local stripe position from a straight line. Weak or noisy stripes can increase this estimate.',size=9.6,color=muted)
    save(f,'straightness')
if __name__=='__main__':
    wavefront()
    z=pd.read_csv(T/'alignment_decomposition.csv')
    which=[k for k in range(4) if len(z[z.fold==k])==6]
    if which:detail(which)
    if len(scores)==108:trajectory(range(4))
