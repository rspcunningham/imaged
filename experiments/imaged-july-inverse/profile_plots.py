from figures import *
def curves(n):
    fig=plt.figure(figsize=(12.4,8.25))
    head(fig,'Rim growth and brightness across the finest bars',
              'All three reconstructions use the same chart positions. One unit of intensity is the mean of the white reference patch.')
    for i,m in enumerate(main):
        x=.070+i*.319
        fig.add_artist(Line2D([x,x+.036],[.829,.829],transform=fig.transFigure,lw=2.75,c=colors[m]))
        fig.text(x+.047,.829,names[m],size=11.2,va='center',weight='bold',color=colors[m])
    t=pd.read_csv(D/'edge_profiles.csv')
    b=pd.read_csv(D/'bar_profiles.csv')
    for j,title in enumerate(['Mean edge profile','Rim during optimization','Across the vertical 9.3 bars','Across the horizontal 9.3 bars']):
        x=.079+j%2*.478;y=.509-(j//2)*.384
        fig.text(x,y+.258,title,size=11.8,weight='bold')
        ax=fig.add_axes([x,y,.404,.235])
        ax.grid(axis='y')
        if j!=1:ax.axhline(1,color=muted,ls=':',lw=1.1)
        if j>=2:
            for center in [-1,0,1]:ax.axvspan(center-.25,center+.25,color='#e3e9ee',lw=0,zorder=-4)
        for key in main:
            step=n if key!='network' else 0
            if j==0:
                e=t[(t.method==key)&(t.step==step)].groupby('offset').intensity.mean()
                ax.plot(e.index,e,lw=2,c=colors[key])
                ax.set_xlim(-15,34);ax.set_xticks([-15,-10,-5,0,5,10,15,20,25,30])
                ax.set_ylabel('Intensity');ax.set_xlabel('Object pixels from edge')
            elif j==1:
                if key=='network':
                    ax.axhline(T.loc[(key,0),'halo'],lw=1.8,ls='--',c=colors[key])
                else:
                    df=pd.read_csv(D/key/'trace.csv')
                    df=df[df.step<=n]
                    ax.plot(df.step,df.halo,color=colors[key],lw=2)
                ax.set_xlim(0,n);ax.set_xlabel('Updates');ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                ax.set_ylabel('Average excess over white')
            else:
                region=['9.3 X','9.3 Y'][j-2]
                q=b[(b.method==key)&(b.step==step)&(b.feature==region)]
                ax.plot(q.position,q.intensity,lw=2,c=colors[key])
                ax.set_xlim(-1.25,1.25);ax.set_xticks([-1,-.5,0,.5,1]);ax.set_xlabel('Distance in bar periods');ax.set_ylabel('Intensity')
        if j!=1:ax.set_ylim(bottom=0)
        if j==2:ax2=ax
        if j==3:
            ymax=max(ax2.get_ylim()[1],ax.get_ylim()[1]);ax2.set_ylim(0,ymax);ax.set_ylim(0,ymax)
    fig.text(.034,.026,'Gray bands mark expected dark bars from the earlier bright-field registration. Profiles were sampled at fixed coordinates, without a shift search.',size=9.8,color=muted)
    save(fig,'profiles')
def controls(n):
    fig=plt.figure(figsize=(13.1,7.1))
    head(fig,'Same optimizer, different starting image',
         f'{n:,} updates   •   Same 97 views and original July forward model   •   Phase, lens, gain and background fitted in every column')
    for j,(m,short) in enumerate([('original','Original'),('network_adam','Network'),('original_gd','Original'),('network_gd','Network')]):
        x=.112+j*.219;w=.206
        if j in [0,2]:fig.text(x+w+.006,.783,['Original sigmoid + AdamW','Direct amplitude + GD'][j//2],weight='bold',size=12,ha='center')
        fig.text(x+w/2,.718,short+' start',size=11,ha='center',weight='bold',color=colors[m])
        im=get(m,n)
        pic(fig,x,.444,w,.248,im[460:622,452:697])
        pic(fig,x,.224,w,.205,im[251:309,588:698])
        a=T.loc[(m,n)]
        fig.text(x+w/2,.166,f'Rim  {a.halo:.1%}',size=11,color=colors[m],weight='bold',ha='center')
        fig.text(x+w/2,.110,f'9.3 gaps  {int(a.fine_gaps)}/4',size=10.5,color=ink,ha='center')
    fig.text(.03,.55,'8.1',weight='bold',size=12)
    fig.text(.03,.324,'9.3',weight='bold',size=12)
    fig.text(.03,.033,'Only the initial amplitude changes within each pair. The original solver limits the starting amplitude to just inside the interval from 0 to 1.',size=9.8,color=muted)
    save(fig,'controls')
if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 1000
    controls(n);curves(n)
