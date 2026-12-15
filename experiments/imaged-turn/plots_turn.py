"""Charts on a fixed scale and summaries of the held-out direction tests."""
from base import *
from turn_stats import read
from paper import make,text,pane,rule,panel,matplotlib,plt,ink,muted,gray,orange,teal,blue,effects
from sampling import crop,rect,white
import pandas as pd
ROOT=HERE
RES=OUT
ARMS=ALL
LABEL=TAGS
ALL='G'+ARMS
SHOW='GFOLTV'
COLORS=dict(G=muted,F='#53677a',O='#465962',P='#7089b9',L='#255798',R='#67a99a',T='#00746a',U='#ab8dbf',V='#78409b')
def header(f,x,y,a,ref='Ground truth',fs=13.4):
    col=COLORS[a]
    rule(f,x,y+1,5,19,col)
    text(f,x+12,y,ref if a=='G' else a+'   '+LABEL[a],fs,col,True)
def export(f,name,big=1):
    f.savefig(RES/(name+'.png'),dpi=96)
    plt.close(f)
NAMES={'aligned':'Unseen rings','rotate':'Unseen rotated rings','spiral':'Unseen spiral','angles':'Unseen random angles','disk':'Unseen random disk','nominal':'Nominal microscope','july':'July'}
CODES={'aligned':'Rings','rotate':'Turned','spiral':'Spiral','angles':'Angles','disk':'Disk','nominal':'Nominal','july':'July'}
ALL='G'+ARMS

def intensity(tag):
    real=tag=='july'
    if real:
        raw=np.load(BASE/'imaged-july-whole/observations.npy',mmap_mode='r')[0].astype('d')
        out={'G':crop(raw,rect)/crop(raw,white).mean()}
        w=read('july').set_index('model').white
    else:
        out={'G':(np.load(BASE/'imaged-inverse-demo/target.npy').astype('d')/.55)**2}
    with np.load(RES/(tag+'.npz')) as f:
        for a in ARMS:
            z=f[a].astype('d')
            out[a]=z**2/(w[a] if real else .55**2)
    return out

def scores(tag):
    if tag=='july':
        d=read('july').set_index('model')
        return ['One measured image']+[f'Rim {d.loc[k,"rim"]:.1f}%    /    Contrast {d.loc[k,"bf_strength"]:.3f}' for k in ARMS]
    df=read('charts')
    d=df[(df.case==tag)&((df.seed==df[df.case==tag].seed.min()))].set_index('model')
    assert len(d)==8
    return ['Known object']+[f'Rim {d.loc[k,"halo_percent"]:.1f}%    /    Error {d.loc[k,"finest_intensity_rmse"]:.3f}' for k in ARMS]

def scale_bar(ax,mult):
    x=22; h=319; half=5*2.7/1.12
    ln=ax.plot([(x-half)*mult,(x+half)*mult],[h*mult]*2,c=ink,lw=2.6,solid_capstyle='butt')[0]
    ln.set_path_effects([effects.withStroke(linewidth=4.6,foreground='white')])
    ax.text(x*mult,(h-4)*mult,'10 µm',fontsize=9.3,ha='center',va='bottom',color=ink,
        path_effects=[effects.withStroke(linewidth=2,foreground='white')])


def chart(tag,keys=SHOW):
    ims=intensity(tag);real=tag=='july'
    title='July   /   Real microscope, no retraining' if real else 'Synthetic chart   /   '+NAMES[tag]+('  01' if tag!='nominal' else '')
    cap=dict(zip(ALL,scores(tag)))
    w=261 if keys==SHOW else 243;sep=13;h=w*325/240 if real else w
    W=2*24+len(keys)*w+(len(keys)-1)*sep
    f=make(W,h+233)
    text(f,24,15,title,20.5,ink,True)
    text(f,24,57,'97 views   /   Ring 3 excluded   /   F starts at 6,144 updates   /   All other fits add 2,048 updates   /   Δ means difference loss',12.0,muted)
    for i,k in enumerate(keys):
        x=24+i*(w+sep)
        rule(f,x,93,w,2,COLORS[k])
        header(f,x,119,k,'Centre LED' if real else 'Ground truth',13.05)
        text(f,x,148,cap[k],11.2 if keys==SHOW else 10.35,muted)
        u=panel(f,x,180,w,ims[k],1.30 if real else 1.7,interp='bilinear' if (not i and real) else 'hanning')
        if real:scale_bar(u,1 if not i else 4)
    note=('Rim is excess brightness at three edges. Contrast measures strength at the finest spacing. July has no exact high-resolution reference.'
          if real else 'Scores describe this setup. Error is intensity RMSE on the two finest triplets. Rim is excess brightness at plain edges. Smaller values are better.')
    text(f,24,h+197,note,11.5,muted)
    export(f,CODES[tag]+('' if keys==SHOW else '-all'))
def zoom():
    f=make(1430,850)
    text(f,22,14,'The finest bars and the July edge',19,ink,True)
    text(f,22,54,'All columns use the same locations and display limits. Synthetic rows show both orientations. The July reference is the centre LED.',11.8,muted)
    data={a:intensity(a) for a in ('aligned','disk','spiral','july')}
    for i,k in enumerate(SHOW):
        x=153+i*212
        header(f,x,103,k,'Reference',12)
        for j,a in enumerate(['aligned','disk','spiral']):
            for r,y in enumerate([341,470]):
                panel(f,x+101*r,143+j*119,98,data[a][k][y-32:y+32,460:524],1.70)
        s=1 if i==0 else 4
        for y,l,t,w,h in [(511,94,215,30,18),(655,33,87,52,32)]:
            panel(f,x,y,199,data['july'][k][s*t:s*(t+h),s*l:s*(l+w)],1.70,interp='nearest' if i else 'bilinear')
    for j,(y,a,b) in enumerate([(167,'Rings','9.3'),(287,'Disk','9.3'),(406,'Spiral','9.3'),(546,'July','9.3'),(693,'July','Square edge')]):
        text(f,22,y,a,13,ink,True);text(f,22,y+25,b,11,muted)
    rule(f,22,492,1385,1)
    text(f,22,800,'Each row shows one held-out setup. Δ denotes difference loss. Higher contrast can strengthen genuine stripes and misplaced structure.',11.4,muted)
    export(f,'Details',1.5)

def deletion():
    d=read('axis');d=d[d.layout=='rings'].set_index(['axis','model'])
    f=make(1430,824)
    text(f,22,14,'Does the middle stripe disappear when it is removed?',19.5,ink,True)
    text(f,22,53,'A black stripe is erased, then all 97 measurements are regenerated. At the erased position the intensity should increase by 100% of white.',12.0,muted)
    with np.load(RES/'delete_aligned.npz') as z:
        for i,key in enumerate(SHOW):
            x=153+i*212
            header(f,x,102,key,fs=11.9)
            for j,axis in enumerate('XY'):
                y=144+j*306
                im=(z[axis+key].astype('d')/.55)**2
                for b in [0,1]:
                    panel(f,x+b*101,y,98,im[b],1.7,interp='nearest')
                    text(f,x+49+101*b,y+104,['Before','After'][b],10.1,muted,ha='center')
                panel(f,x+50,y+136,99,im[1]-im[0],1,-1,cmap='RdBu_r')
                if not i:v=1.;n=0
                else:
                    v=d.loc[(axis,key),'change']
                    n=int(d.loc[(axis,key),'reversals'])
                text(f,x+100,y+243,f'{100*v:+.1f}%  mean',11.6,orange if v<0 else ink,True,ha='center')
                text(f,x+100,y+265,f'{n}/24  reversed' if i else 'Ideal change',10.5,orange if n else muted,ha='center')
    for j,axis in enumerate(['Vertical','Horizontal']):
        y=144+j*306
        text(f,22,y+28,axis,12.4,ink,True);text(f,22,y+53,'Group 9.3',11.6,muted)
        text(f,22,y+155,'After',11.5,ink,True);text(f,22,y+178,'− Before',11.5,ink,True)
    rule(f,22,438,1385,1)
    text(f,22,775,'Images show the first ring setup. Numbers average all 24 setups. Red means brighter. Blue means darker. A reversal means the erased centre got darker.',11.3,muted)
    export(f,'Deletion',1.5)

def rotations():
    stats=read('rotation_summary').set_index(['angle','model'])
    f=make(1427,1012)
    text(f,22,13,'Can the model tell two objects apart using light direction alone?',19.4,ink,True)
    text(f,22,54,'Identical camera readings, different assignments to lights. Each row shows the A − B amplitude difference after rotating the objects and the lights together.',11.6,muted)
    with np.load(RES/'pairs.npz') as images:
        for i,key in enumerate(SHOW):
            x=150+211*i
            header(f,x,106,key,fs=12)
            for j,ang in enumerate((0,22.5,45,90)):
                y=151+199*j
                v=images[f'{key}_{ang}']
                panel(f,x+17,y,154,v[0]-v[1],.27,-.27,interp='bilinear',cmap='RdBu_r')
                if i:
                    r=stats.loc[(ang,key)]
                    text(f,x+94,y+159,f'{100*r.gain:+.3f}%' if abs(r.gain)>=.000005 else '≈ 0.000%',11.3,COLORS[key],True,ha='center')
                else:
                    text(f,x+94,y+159,'100%',11.3,muted,True,ha='center')
                    text(f,22,y+65,f'{ang}°',16,ink,True)
    text(f,22,950,'Images show test pair 001. The percentages measure how much of the true change was recovered over 128 pairs at each angle. White indicates no change.',11.25,muted)
    text(f,22,974,'Δ denotes difference loss. T rotates the pairs. V also randomizes light positions. Both members of each test pair run independently.',11.25,muted)
    export(f,'Rotation',1.5)

def comparison():
    fig=make(1520,887)
    text(fig,28,15,'Can rotated training pairs teach the model to use illumination direction?',19,ink,True)
    text(fig,28,58,'All continuations start from F and train another 2,048 updates. Each plain and Δ pair differs only in the loss. Δ adds difference loss.',12,muted)
    x0=274;w=151;row=46
    for i,t,c in [(0,'NO PAIRS',muted),(2,'FIXED PAIRS',blue),(4,'ROTATED PAIRS',teal),(6,'ROTATED DISK PAIRS','#78409b')]:
        x=x0+i*w
        rule(fig,x,100,2*w-5,2,c);text(fig,x+2,111,t,10.9,c,True)
    for i,k in enumerate(ARMS):
        text(fig,x0+(i+.5)*w,141, (k+'   '+('Start' if k=='F' else 'More scenes' if k=='O' else 'Plain' if i%2==0 else 'With Δ')),11.3,COLORS[k],True,ha='center')
    q=read('rotation_summary');extra=read('fresh_summary');scores=read('summary');july=read('july')
    def ordered(d,col):return d.set_index('model').loc[list(ARMS),col].values
    def line(y,label,v,fmt,quality):
        text(fig,29,y+10,label,12.1,ink)
        good=quality(v)
        best=np.argmax(good)
        for i,val in enumerate(v):
            x=x0+i*w
            r=np.clip(good[i],0,1)
            tint=np.array([240,244,248])*(1-r)+np.array([143,207,196])*r
            rule(fig,x,y,w-4,row-4,tint/255)
            text(fig,x+(w-4)*.5,y+10,fmt(val),12.2,ink if val>=0 else orange,i==best and (max(good)-min(good))>1.e-5,ha='center')
    def fmt(v):return ('≈0%' if abs(v)<.0005 else f'{v*100:.1f}%'.replace('-','−'))
    def fmt2(v):return f'{v:.4f}'
    text(fig,29,189,'Recovered change on pairs    /    100% is ideal, 0% means no correct component',13.4,ink,True)
    for j,ang in enumerate((0,22.5,45,90)):
        line(225+j*row,f'{ang}°   ·   symmetric',ordered(q[q.angle==ang],'gain'),(lambda x:f'{100*x:.3f}%') if ang==45 else fmt,lambda v:1-abs(1-v))
    for j,kind in enumerate(['symmetric','disk']):
        f=extra[(extra.layout==kind)&(extra['mode']=='true')]
        line(225+(4+j)*row,'Random   ·   '+kind,ordered(f,'gain'),fmt,lambda v:1-abs(1-v))
    text(fig,29,524,'Other tests    /    Smaller bar error and halo are better. A deleted stripe should brighten by 100%.',13.3,ink,True)
    for j,kind in enumerate(['rings','disk','spiral']):
        line(560+j*row,kind.title()+'   ·   bar error',ordered(scores[scores.layout==kind],'finest_intensity_rmse'),fmt2,lambda v:(.52-v)/.24)
    line(560+3*row,'Rings   ·   deletion',ordered(scores[scores.layout=='rings'],'delta'),fmt,lambda v:1-abs(1-v))
    line(560+4*row,'July   ·   halo',ordered(july,'rim')/100,fmt,lambda v:1-v/.4)
    text(fig,29,807,'Pair rows use 128 object pairs per test. The random-angle rows share 128 fresh pairs. Bar scores average 24 ring, 12 disk and 8 spiral setups.',11.2,muted)
    text(fig,29,838,'Darker shading means closer to the ideal within a metric. July uses one measured field. Its halo is excess brightness over a white reference.',11.2,muted)
    export(fig,'Overview')
if __name__=='__main__':
    if '--pairs' in sys.argv:rotations()
    else:
        comparison()
        for tag in NAMES:
            chart(tag)
            if tag in ['july','aligned','disk']:chart(tag,ALL)
        zoom();deletion();rotations()
