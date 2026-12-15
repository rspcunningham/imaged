from figures import *
def learning():
    vals=read('validation')
    colors=['#245995','#007068','#a24e1d']
    f=make(1450,675)
    text(f,24,15,'Learning curves across training distributions',19.1,ink,True)
    text(f,24,55,'The training targets are different in the two rows. The validation sets are identical for all six models and contain 32 ordinary and 32 enriched crops.',11.9,muted)
    for i,key in enumerate(['Rings','Random angles','Random disk']):
        ofs=[25,222,495][i]
        rule(f,ofs,108,42,3,colors[i])
        text(f,ofs+50,98,key,11.5,colors[i],True)
    x0=187
    for i,title in enumerate(['Training error','Validation on ordinary crops','Validation on enriched crops']):
        x=x0+i*427
        text(f,x,147,title,12.6,ink,True)
        for j,group in enumerate(('ABC','DEF')):
            y=194+j*221
            if i==0:
                text(f,24,y+50,group[0]+'   '+group[1]+'   '+group[2],13.6,ink,True)
                text(f,24,y+78,'Ordinary' if j==0 else 'Enriched',11.9,muted)
            ax=pane(f,x,y,345,172)
            for h,a in enumerate(group):
                if i==0:
                    z=read(a+'_training')
                    z=z[z.step>=128];v=z.rmse
                    ax.plot(z.step,v,c=colors[h],lw=1.45)
                else:
                    key='original' if i==1 else 'enriched'
                    z=vals[vals.model==a]
                    ax.plot(z.step,z[key],c=colors[h],lw=1.55,marker=['o','s','D'][h],ms=4)
                    span=vals[key].max()-vals[key].min()
                    ax.set_ylim(vals[key].min()-.1*span,vals[key].max()+.1*span)
                ax.set_xticks([2048,4096,6144])
                ax.set_xlim((0 if not i else 1820),6370)
                ax.grid(c=gray,lw=.7)
    text(f,24,631,'Horizontal axes show updates. Vertical axes show amplitude RMSE. Validation limits are shared within each column. Training limits vary by row.',11.3,muted)
    export(f,'Curves')
if __name__=='__main__':learning()
