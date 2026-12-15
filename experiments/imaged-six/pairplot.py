from figures import *
def summary():
    stats=read('rotation_summary').set_index(['model','angle'])
    f=make(1454,703)
    text(f,24,15,'A small response can point in the right direction',19.7,ink,True)
    text(f,24,58,'For each angle, 128 pairs have identical raw frames. Only the assignment of frames to light directions differs between the two objects.',11.9,muted)
    for i,a in enumerate(ARMS):
        x=22+i*229
        seg=pane(f,x,101,38,16)
        seg.plot([0,1],[0,0],lw=2,c=COLORS[a],ls=['-','--',':'][i%3])
        seg.set_axis_off()
        text(f,x+42,99,a+'   '+LABEL[a],11.4,COLORS[a],True)
    a0=[84,561,1038]
    for j,(label,title,descr) in enumerate([('choice','Right object','Score each prediction separately'),('pair_match','Right assignment','Match both predictions to both objects'),('gain','Recovered change','Project the difference onto the true one')]):
        x=a0[j]
        text(f,x,163,title,14.2,ink,True);text(f,x,193,descr,11.35,muted)
        ax=pane(f,x,245,358,297)
        ax.set_xticks(range(4),['0°','22.5°','45°','90°'])
        ax.set_xlim(-.12,3.12)
        if j<2:ax.set_ylim(.12,.99);ax.set_yticks([.2,.3,.4,.5,.6,.7,.8,.9])
        else:ax.set_ylim(-.0011,.0025)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=0 if j<2 else 2))
        ax.grid(c=gray,lw=.7)
        ax.axhline(0 if j==2 else .5,lw=1.2,ls='--',c=muted)
        for i,k in enumerate(ARMS):
            v=stats.loc[k].sort_index()[label].to_numpy()
            ax.plot(range(4),v,c=COLORS[k],ms=5 if k!='F' else 7,marker=['o','s','D'][i%3],lw=1.8 if k!='F' else 3,ls=['-','--',':'][i%3])
    text(f,24,593,'Model F favours the right assignment in 80–93% of pairs. The amplitude it recovers is at most 0.21% of the true change.',12.4,ink,True)
    text(f,24,634,'The first two axes show how often the result is correct. The right axis measures the size of the recovered signal and is magnified around zero.',11.4,muted)
    text(f,24,660,'The dashed reference marks chance for the first two tests and no response for the third. The 100% target is far beyond the third axis.',11.4,muted)
    export(f,'PairScores')
if __name__=='__main__':summary()
