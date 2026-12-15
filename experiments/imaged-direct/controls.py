"""Measurement sensitivity and translation consistency of the two estimators."""
from figures import *

def plot_control():
    f=fig(1220,605)
    lab(f,24,14,'Do the fine bars follow the measurements?',ink,17,True)
    lab(f,24,49,'The middle stripe is removed from one triplet at a time. Each network receives all 97 newly simulated exposures.',mute,11)
    for i,k in enumerate(['truth','cnn','transformer']):
        col=145+351*i
        lab(f,col,91,titles[k],colors[k],14,True)
        lab(f,col,121,'Present',mute,10.7)
        lab(f,col+164,121,'Removed',mute,10.7)
        base=synthetic()[k]
        values=pd.read_csv(D/'deletion.csv')
        for axis,cy,y in [('X',341,151),('Y',470,365)]:
            if k=='truth':
                post=base.copy()
                v,u=np.indices(base.shape)
                v-=cy;u-=492
                if axis=='Y':u,v=v,u
                post[(abs(u)<14.948/4)&(abs(v)<1.25*14.948)]=1.
                levels=[0.,1.]
            else:
                post=(np.load(D/f'del_{axis}_{k}.npy')/.55)**2
                row=values.query('axis==@axis and method==@k').iloc[0]
                levels=row.before,row.after
            for j,a in enumerate([base,post]):
                x=col+164*j
                show(f,x,y,150,150,a[cy-28:cy+28,464:520],1.7,False,'nearest')
                lab(f,x+75,y+159,f'{levels[j]:.1%}',colors[k],12,True,'center')
    lab(f,24,216,'Vertical',ink,12,True)
    lab(f,24,430,'Horizontal',ink,12,True)
    lab(f,24,569,'Values show the average intensity at the middle stripe’s location as a percentage of clear glass. The target after removal is 100%.',mute,10.6)
    save(f,'deletion',192)

def plot_translation():
    f=fig(1110,485)
    lab(f,24,13,'What changes when the chart moves?',ink,17,True)
    lab(f,24,52,'Each dot is a reconstruction after undoing the known shift. The horizontal line is the mean for each method.',mute,11)
    for j,(name,title) in enumerate([('placements','Move the object and simulate again'),('grid','Slide the same 97 images across the input grid')]):
        tab=pd.read_csv(D/f'{name}.csv')
        ax=pane(f,86+528*j,129,447,236)
        ax.grid(axis='y',color=grid)
        ax.set_title(title,pad=14,weight='bold',fontsize=11.8)
        ax.set_ylim(.1,.6)
        ax.set_ylabel('Finest bar error  ·  RMSE')
        for i,k in enumerate(['cnn','transformer']):
            g=tab[tab.method==k]
            y=g.finest_intensity_rmse.to_numpy()
            x=np.linspace(-.27,.27,len(g))+i
            ax.scatter(x,y,c=colors[k],s=24,alpha=.74,linewidth=0)
            ax.hlines(y.mean(),i-.33,i+.33,color=colors[k],lw=1.8)
        ax.set_xticks([0,1],['CNN','Transformer'])
        ax.set_xlim(-.5,1.5)
        lab(f,86+528*j,400,['16 positions within one camera pixel','64 whole-pixel translations, with periodic wraparound'][j],mute,10.8)
    lab(f,24,451,'The second test keeps the measurement values fixed. Variation there reflects dependence on the model’s sampling grid.',mute,10.6)
    save(f,'translation',192)
if __name__=='__main__':plot_control();plot_translation()
