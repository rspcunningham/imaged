from paper import *
import pandas as pd
def paired():
    d=pd.read_csv(O/'per_setup.csv')
    d['fidelity']=100*d.deletion_error
    d['delta_pc']=100*d.delta
    f=make(1450,603)
    text(f,25,16,'The same model can reduce halos and lose fine detail',18.5,ink,True)
    text(f,25,56,'Each dot is an unseen simulated microscope. The horizontal axis is the 1×1 control. The vertical axis is the alternating model. Lower is better on all three plots.',11.4,muted)
    for j,(col,title,fmt) in enumerate([('rim_error','Plain-edge brightness error','%'),('finest_intensity_rmse','Finest bars, intensity RMSE',''),('fidelity','Error in stripe response','%')]):
        q=d.pivot(index='seed',columns='model',values=col)[['point','alt']]
        x=82+j*477
        text(f,x,110,title,13.4,ink,True)
        ax=pane(f,x,157,323,300)
        lo=q.to_numpy().min();hi=q.to_numpy().max(); pad=.08*(hi-lo)
        lo=max(0,lo-pad);hi+=pad
        ax.plot([lo,hi],[lo,hi],c='#8ba5b4',ls='--',lw=1.4)
        ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
        for group,subset,c,dx in [('Rings',q.index<900000,blue,0),('Spirals',q.index>=900000,orange,166)]:
            vals=q[subset]
            ax.scatter(vals.point,vals.alt,s=44,c=c,alpha=.87,zorder=5,ec='white',lw=.85)
            text(f,x+dx,506,group+'   '+str((vals.alt<vals.point).sum())+'/'+str(len(vals)),11.3,c,True)
        if fmt:
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100,decimals=0))
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100,decimals=0))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.grid(color=gray)
        ax.set_ylabel('Alternating',labelpad=10)
    text(f,25,552,'Counts give setups where the alternating model has lower error. The right panel measures the response to deleting a real stripe and regenerating the camera images.',10.9,muted)
    save(f,'Tradeoff')
if __name__=='__main__':paired()
