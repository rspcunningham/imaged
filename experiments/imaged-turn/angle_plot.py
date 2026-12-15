from plots_turn import *
from base import write

def sweep_stats():
    a=read('pairs')
    df=pd.concat((a[a.model.isin(list('LTV'))],read('sweep')),ignore_index=True)
    rows=[]
    assert len(df)==128*3*17
    ix=np.random.default_rng(7550).integers(128,size=(3000,128))
    for (model,ang),g in df.groupby(['model','angle']):
        g=g.sort_values('seed')
        assert len(g)==g.seed.nunique()==128
        d=g.blind_mse.to_numpy()
        boot=d[ix].mean(1)
        r=dict(model=model,angle=ang)
        for key,field in [('gain','projection'),('skill','delta_mse'),('choice','correct')]:
            z=g[field].to_numpy()
            means=z[ix].mean(1)
            val=z.mean()
            if key!='choice':means/=boot;val/=d.mean()
            if key=='skill':means=1-means;val=1-val
            l,h=np.quantile(means,[.025,.975])
            r[key]=val;r[key+'_lo']=l;r[key+'_hi']=h
        rows.append(r)
    write('angle_summary',rows)
    return pd.DataFrame(rows)

def chart_angle():
    df=sweep_stats()
    fig=make(1420,712)
    text(fig,29,19,'How much fine detail follows the light direction?',20,ink,True)
    text(fig,29,63,'The object and lights rotate together. Each point uses the same 128 held-out pairs. Shading shows 95% intervals across pairs.',12.4,muted)
    for a,x,name in [('L',29,'Fixed pairs'),('T',337,'Randomly rotated pairs'),('V',839,'Randomly rotated pairs with disk layouts')]:
        rule(fig,x,118,24,4,COLORS[a]);text(fig,x+35,109,a+'    '+name,12.5,COLORS[a],True)
    for j,(field,title) in enumerate([('gain','Recovered change'),('skill','Reduction in difference error')]):
        x=93+695*j
        text(fig,x-10,167,title,14.4,ink,True)
        ax=pane(fig,x,218,580,351)
        submin=100*df[field+'_lo'].min(); floor=min(-10,10*np.floor(submin/10)-2)
        top=max(115,10*np.ceil(100*df[field+'_hi'].max()/10))
        ax.set_xlim(-2,92);ax.set_ylim(floor,top)
        ystep=25 if floor>=-65 else 50
        ys=np.arange(ystep*np.ceil(floor/ystep),top+1,ystep)
        ax.set_yticks(ys,[str(int(v))+'%' for v in ys],fontsize=10.5)
        ax.set_xticks([0,15,30,45,60,75,90],[str(a)+'°' for a in [0,15,30,45,60,75,90]],fontsize=11.2)
        ax.grid(axis='y',color='#dfe6ed',linewidth=.85)
        ax.axhline(0,color='#879bab',linewidth=1)
        ax.axvline(45,color='#a1b1c1',linestyle='--',linewidth=1)
        for a,m in zip('LTV','os^'):
            v=df[df.model==a].sort_values('angle');angle=v.angle.to_numpy()
            ax.fill_between(angle,100*v[field+'_lo'].to_numpy(),100*v[field+'_hi'].to_numpy(),color=COLORS[a],alpha=.09,lw=0)
            ax.plot(angle,100*v[field],color=COLORS[a],marker=m,ms=5.3,markeredgewidth=.7,markeredgecolor='white',lw=2.1)
    text(fig,29,621,'All three models use difference loss. The left panel measures change along the correct pattern. The right also penalizes unrelated changes.',12.0,ink)
    text(fig,29,655,'100% is ideal. Identical predictions score 0% on both. The test layouts are symmetric. At 45° only the signs of the assigned coordinates change.',11.8,muted)
    export(fig,'AnglesTest')
    print(df.pivot(index='angle',columns='model',values='gain').round(5))
if __name__=='__main__':chart_angle()
