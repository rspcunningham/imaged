from figures import *
def overview():
    f=make(1496,786)
    text(f,24,14,'Fine-detail recovery across the six training conditions',19,ink,True)
    text(f,24,54,'Each point averages the same 24 ring setups. The lines connect each original training set to its fine-detail variant. July uses one real field.',11.9,muted)
    d=read('per_setup');stats=d[d.layout=='rings'].groupby('model').mean(numeric_only=True)
    o=read('ordinary').set_index('model')
    j=read('july').set_index('model')
    metrics=[
      ('Finest bars',stats.finest_intensity_rmse,'Intensity RMSE   ·   lower is better','%.3f'),
      ('Vertical stripe removed',stats.X*100,'% of expected change   ·   ideal 100%', '%.1f'),
      ('Horizontal stripe removed',stats.Y*100,'% of expected change   ·   ideal 100%','%.1f'),
      ('Other objects',o.interior,'Interior amplitude RMSE   ·   lower is better','%.4f'),
      ('July halo',j.rim,'Peak excess over white   ·   ideal 0%','%.1f%%'),
      ('July finest bars',j.bf_strength,'Contrast   ·   no ground truth','%.3f')]
    for i,(key,col) in enumerate([('Original objects  (A, B, C)',blue),('Added detail  (D, E, F)',teal)]):
        ln=pane(f,24+i*344,95,28,17)
        ln.scatter([.5],[.5],s=55,color=col,marker='o' if not i else 'D')
        ln.set_axis_off();text(f,61+i*344,94,key,11.6,col,True)
    for i,(title,values,subtitle,fmt) in enumerate(metrics):
        x=23+494*(i%3);y=146+289*(i//3)
        text(f,x,y,title,13.9,ink,True);text(f,x,y+31,subtitle,11.3,muted)
        v=values.loc[list(ARMS)].to_numpy().reshape(2,3)
        start,end=v.min(),v.max()
        span=max(.0001,end-start)
        t=pane(f,x+113,y+77,280,150)
        t.set_xlim(start-.12*span,end+.12*span);t.set_ylim(-.5,2.5)
        t.set_yticks([2,1,0],['Rings','Angles','Disk'])
        t.set_xticks([]);t.tick_params(axis='y',labelsize=11.1,pad=48)
        for b in range(3):
            y0=2-b
            t.plot([start-.05*span,end+.05*span],[y0,y0],color=gray,lw=.95)
            v0,v1=v[:,b]
            t.plot([v0,v1],[y0,y0],color='#aabac5',lw=2.7)
            for h,vv in enumerate([v0,v1]):
                color=teal if h else blue
                t.scatter([vv],[y0],s=57,c=color,marker='D' if h else 'o',zorder=5)
                goesright=(h==1)==(v1>=v0)
                t.annotate(fmt%vv,xy=(vv,y0),textcoords='offset points',xytext=(10 if goesright else -10,0),color=color,
                    va='center',ha='left' if goesright else 'right',fontsize=10.7,weight='bold',annotation_clip=False)
    rule(f,24,409,1445,1)
    text(f,24,729,'Higher July contrast can accompany displaced or missing stripes. Stripe deletion measures the centre after re-rendering the entire measurement stack.',11.4,muted)
    export(f,'Scores')
if __name__=='__main__':overview()
