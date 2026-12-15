"""Quadratic coordinate experiment. All figures are generated directly from the model outputs."""
from base import *
from quadstats import joined,read
from paper import make,text,pane,rule,panel,matplotlib,plt,ink,muted,gray,orange,teal,blue,effects
from sampling import crop,rect,white
import pandas as pd
color={'F':'#516677','G':'#516677','T':'#426a9e','V':'#426a9e','Q':'#007667','D':'#007667','A':'#b64b11','U':'#6f78ac','N':'#805196'}
labels={'F':'Disk + fine','T':'Original','V':'Original','Q':'Quadratic','D':'Quadratic','A':'Unsigned','U':'Plain','N':'Plain + quad'}
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=96)
    plt.close(fig)
def linechart():
    d=read('angle_summary')
    fig=make(1480,760)
    text(fig,29,19,'Do quadratic coordinates help at 45°?',22,ink,True)
    text(fig,29,67,'The same 128 unseen pairs at each angle. Both the objects and the lights rotate. Each model trained with difference loss.',12.8,muted)
    for x,key,name in [(34,'V','Original coordinate inputs'),(477,'D','Add   x² − y²   and   2xy'),(926,'A','Sign control   ·   add   x² − y²   and   |2xy|')]:
        rule(fig,x,124,28,4,color[key])
        text(fig,x+40,116,name,12.7,color[key],True)
    for j,(codes,title) in enumerate([('TQ','Training with rotated symmetric pairs'),('VAD','Training with rotated disk pairs')]):
        x=99+j*717
        text(fig,x-5,177,title,15,ink,True)
        ax=pane(fig,x,243,590,328)
        top=max(110,10*np.ceil(d[d.model.isin(list(codes))].high.max()*10)+4)
        ax.set_ylim(-6,top);ax.set_xlim(-2,92)
        ax.grid(axis='y',color='#dde6ec',lw=.9)
        ax.axvline(45,color='#90a8bd',lw=1.1,ls='--')
        ax.axhline(0,color='#829aae',lw=1)
        ax.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'],fontsize=11)
        ax.set_xticks(range(0,91,15),[str(y)+'°' for y in range(0,91,15)],fontsize=11)
        for key in codes:
            g=d[d.model==key].sort_values('angle')
            a=g.angle.to_numpy()
            assert len(a)==17
            ax.fill_between(a,100*g.low.to_numpy(),100*g.high.to_numpy(),color=color[key],alpha=.10,linewidth=0)
            ax.plot(a,100*g.gain.to_numpy(),c=color[key],marker='s' if key in 'QD' else ('^' if key=='A' else 'o'),mec='white',mew=.65,ms=6.4,lw=2.4 if key in 'QD' else 2,ls='--' if key=='A' else '-')
            at=float(g[g.angle==45].gain.iloc[0])*100
            value=f'{at:.3f}%' if abs(at)<1 else f'{at:.1f}%'
            text(fig,x+codes.index(key)*210,623,labels[key]+'   '+value,11.7,color[key],True)
        text(fig,x-10,213,'Recovered change',11.5,muted)
        text(fig,x-65,623,'45°',11.8,ink,True)
    text(fig,29,682,'100% means the correct component has its full amplitude. 0% means no aligned change. This measure can miss errors in the rest of the image.',11.7,ink)
    text(fig,29,716,'Shading shows 95% bootstrap intervals across pairs. At 45°, only coordinate signs distinguish the two inputs. The camera pixels are identical.',11.6,muted)
    save(fig,'Angles')
cols='GFTQVAD'
def heads(fig,w,margin,gap,y,ref='Ground truth',titles=True):
    for j,k in enumerate(cols):
        x=margin+j*(w+gap)
        col=color[k]
        txt={'G':ref,'F':'Disk + fine','V':'Original','T':'Original','A':'Unsigned','D':'Signed','Q':'Signed'}[k]
        text(fig,x,y,txt,13.6,col,True)
    if titles:
        for first,n,title,col in [(1,1,'START',muted),(2,2,'ROTATED SYMMETRIC PAIRS',ink),(4,3,'ROTATED DISK PAIRS',ink)]:
            x=margin+first*(w+gap)
            rule(fig,x,y-39,(w+gap)*n-gap,2,col)
            text(fig,x,y-31,title,10.2,col,True)
def pair_examples():
    w,gap,x0=178,14,144
    f=make(1510,861)
    text(f,25,16,'What changes when only the light assignments change?',19.6,ink,True)
    text(f,25,58,'The same camera images go into both reconstructions. Red and blue show the predicted difference between the two objects.',12,muted)
    heads(f,w,x0,gap,154)
    p=read('primary_summary').set_index(['model','angle'])
    with np.load(PREVOUT/'pairs.npz') as old,np.load(OUT/'pairs.npz') as new:
        for i,a in enumerate([0,22.5,45]):
            y=192+i*201
            text(f,31,y+57,str(a)+'°',16,ink,True)
            for j,key in enumerate(cols):
                x=x0+j*(w+gap)
                arr=(new if key in NEW or key=='G' else old)[f'{key}_{a}']
                panel(f,x+8,y,160,arr[0]-arr[1],.27,-.27,cmap='RdBu_r',interp='bilinear')
                v=100 if key=='G' else 100*p.loc[(key,a),'gain']
                s=f'{v:.2f}%' if abs(v)<1 else f'{v:.1f}%'
                text(f,x+w/2,y+165,s,11.8,color[key],True,ha='center')
    text(f,26,803,'Images show the first held-out pair. Values are the projected recovery across all 128 pairs. White means little or no change.',11.5,muted)
    text(f,26,827,'Signed adds x² − y² and 2xy. Unsigned uses |2xy| in place of 2xy. Every paired model shown here was trained with difference loss.',11.5,muted)
    save(f,'Examples')
def images(which):
    real=which=='july'
    if real:
        raw=np.load(BASE/'imaged-july-whole/observations.npy',mmap_mode='r')[0].astype('d')
        out={'G':crop(raw,rect)/crop(raw,white).mean()}
        w=read('july').set_index('model').white
    else:out={'G':(np.load(BASE/'imaged-inverse-demo/target.npy').astype('d')/.55)**2}
    zoom={}
    with np.load(OUT/(which+'.npz')) as new,np.load(PREVOUT/(which+'.npz')) as old:
        for a in cols[1:]:
            if a in NEW:
                amp=new[a].astype('d')/255
                if real:zoom[a]=new['bar_'+a].astype('d')**2/w[a]
            else:
                amp=old[a].astype('f')
                if real:
                    zoom[a]=old['bar_'+a].astype('d')**2/w[a]
                    amp=amp.reshape(650,2,480,2).mean((1,3))
                amp=np.rint(amp*255)/255
            out[a]=amp**2/(w[a] if real else .55**2)
    if real:zoom['G']=out['G'][215:233,94:124]
    return out,zoom
def charts():
    examples={}
    for which,title,code in [('aligned','Synthetic chart   /   Unseen ring layout','Rings'),('disk','Synthetic chart   /   Unseen disk layout','Disk'),('july','July   /   Real microscope, no retraining','July')]:
        real=which=='july'
        ims,zoom=images(which)
        examples[which]=zoom if real else ims
        w,gap,x0=237,13,24;h=w*325/240 if real else w
        f=make(1785,238+h)
        text(f,24,14,title,20,ink,True)
        text(f,24,56,'97 views    /    Ring 3 excluded    /    One starting model    /    Each paired fit adds 2,048 updates with difference loss    /    Shared display limits',12,muted)
        heads(f,w,x0,gap,130,'Centre LED' if real else 'Ground truth')
        stats=read('july') if real else joined('charts')
        if not real:
            stats=stats[stats.case==which]
            stats=stats[stats.seed==stats.seed.min()]
        stats=stats.set_index('model')
        for j,k in enumerate(cols):
            x=x0+j*(w+gap)
            if not j:cap='Single exposure' if real else 'Known object'
            elif real:cap=f"Rim {stats.loc[k,'rim']:.1f}%  /  Contrast {stats.loc[k,'bf_strength']:.3f}"
            else:cap=f"Rim {stats.loc[k,'halo_percent']:.1f}%   /   Error {stats.loc[k,'finest_intensity_rmse']:.3f}"
            text(f,x,158,cap,10.7,muted)
            ax=panel(f,x,186,w,ims[k],1.30 if real else 1.70,interp='bilinear' if (real and not j) else 'hanning')
            if real:
                scale=1 if not j else 2
                half=5*2.7/1.12
                ax.plot([(22-half)*scale,(22+half)*scale],[319*scale]*2,c=ink,lw=2.4,path_effects=[effects.withStroke(linewidth=4.2,foreground='white')])
                ax.text(22*scale,315*scale,'10 µm',fontsize=9,ha='center',va='bottom',color=ink,path_effects=[effects.withStroke(linewidth=2,foreground='white')])
        text(f,24,h+202,('Contrast measures the signal at the expected stripe spacing. July has no exact high-resolution reference. Rim measures excess brightness at plain edges.' if real else 'Scores describe the first setup in this test family. Error is intensity RMSE on the finest triplets. Rim is excess brightness at plain edges.'),11.5,muted)
        save(f,code)
    details(examples)
def details(ex):
    w,gap,x0=197,12,158
    f=make(1630,863)
    text(f,24,15,'The finest bars and the response to removing one stripe',20,ink,True)
    text(f,25,59,'The same locations and display limits across all models. Each synthetic row shows one setup. July has no exact high-resolution reference.',12,muted)
    heads(f,w,x0,gap,148,'Reference')
    for i,(top,title,note) in enumerate([(198,'Rings','9.3'),(319,'Disk','9.3'),(447,'July','9.3'),(612,'Removed','Vertical'),(732,'Removed','Horizontal')]):
        text(f,23,top+19,title,13,ink,True);text(f,23,top+46,note,11.4,muted)
    rule(f,23,575,1584,1)
    with np.load(OUT/'delete_aligned.npz') as new,np.load(PREVOUT/'delete_aligned.npz') as old:
        for j,key in enumerate(cols):
            x=x0+j*(w+gap)
            for i,kind in enumerate(['aligned','disk']):
                for r,y in enumerate([341,470]):
                    panel(f,x+101*r,193+121*i,96,ex[kind][key][y-32:y+32,460:524],1.70)
            panel(f,x,438,197,ex['july'][key],1.70,interp='nearest' if j else 'bilinear')
            for i,a in enumerate('XY'):
                orig,erased=(new if key in NEW else old)[a+key]
                delta=(erased.astype('d')**2-orig.astype('d')**2)/.55**2
                panel(f,x+48,593+i*117,99,delta,1,-1,cmap='RdBu_r')
    text(f,23,824,'Bottom rows show the change when the middle black stripe is erased and all views are regenerated. Red means brighter, blue means darker.',11.8,muted)
    save(f,'Details')
if __name__=='__main__':
    linechart()
    pair_examples()
    if '--angles' not in sys.argv:charts()
