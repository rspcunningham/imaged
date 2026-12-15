"""Fixed scales for every view. Scores from full-precision amplitudes, never rendered images."""
from style import *
from analysis import read
from sampling import crop,rect,white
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
    assert len(d)==6
    return ['Known object']+[f'Rim {d.loc[k,"halo_percent"]:.1f}%    /    Error {d.loc[k,"finest_intensity_rmse"]:.3f}' for k in ARMS]

def scale_bar(ax,mult):
    x=22; h=319; half=5*2.7/1.12
    ln=ax.plot([(x-half)*mult,(x+half)*mult],[h*mult]*2,c=ink,lw=2.6,solid_capstyle='butt')[0]
    ln.set_path_effects([effects.withStroke(linewidth=4.6,foreground='white')])
    ax.text(x*mult,(h-4)*mult,'10 µm',fontsize=9.3,ha='center',va='bottom',color=ink,
        path_effects=[effects.withStroke(linewidth=2,foreground='white')])

def chart(tag):
    ims=intensity(tag);real=tag=='july'
    title='July   /   Real microscope, no retraining' if real else 'Synthetic chart   /   '+NAMES[tag]+('  01' if tag!='nominal' else '')
    cap=scores(tag)
    w=262;sep=12;h=w*325/240 if real else w
    W=2*24+7*w+6*sep;f=make(W,h+248)
    text(f,24,15,title,20.5,ink,True)
    text(f,24,59,'97 views    /    Ring 3 excluded    /    1×1 model    /    6,144 updates    /    Same display limits for all reconstructions',12.1,muted)
    for k,title,c in [(1,'ORIGINAL OBJECTS',blue),(4,'OBJECTS WITH ADDED FINE DETAIL',teal)]:
        x=24+k*(w+sep)
        rule(f,x,95,3*w+2*sep,2,c)
        text(f,x,105,title,10.8,c,True)
    for i,k in enumerate(ALL):
        x=24+i*(w+sep)
        header(f,x,141,k,'Centre LED' if real else 'Ground truth',13.4)
        text(f,x,169,cap[i],11.4,muted)
        u=panel(f,x,196,w,ims[k],1.30 if real else 1.7,interp='bilinear' if (not i and real) else 'hanning')
        if real:scale_bar(u,1 if not i else 4)
    note=('Rim is the excess brightness at three plain edges. Contrast measures strength at the finest spacing. July has no exact high-resolution reference.'
          if real else 'Scores refer to this setup. Error is intensity RMSE on the two finest triplets. Rim is excess brightness at plain edges. Both metrics favour values near zero.')
    text(f,24,h+213,note,11.8,muted)
    export(f,CODES[tag],((960 if real else 576)/w) if tag in ('aligned','july','disk','spiral') else 1)
def zoom():
    f=make(1642,850)
    text(f,22,14,'The finest bars and the July edge',19,ink,True)
    text(f,22,54,'The same locations and fixed display scale in every column. Synthetic panels show both orientations. The July reference is the centre LED.',11.8,muted)
    data={a:intensity(a) for a in ('aligned','disk','spiral','july')}
    for i,k in enumerate(ALL):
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
    rule(f,22,492,1597,1)
    text(f,22,800,'Letters identify training conditions. Each row shows one held-out setup. Increasing contrast can strengthen both genuine stripes and misplaced structure.',11.4,muted)
    export(f,'Details',1.5)

def deletion():
    d=read('axis');d=d[d.layout=='rings'].set_index(['axis','model'])
    f=make(1642,824)
    text(f,22,14,'Does the middle stripe disappear when it is removed?',19.5,ink,True)
    text(f,22,53,'A black stripe is erased, then all 97 measurements are regenerated. At the erased position the intensity should increase by 100% of white.',12.0,muted)
    with np.load(RES/'delete_aligned.npz') as z:
        for i,key in enumerate(ALL):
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
    rule(f,22,438,1597,1)
    text(f,22,775,'Images show the first ring setup. Numbers average all 24 setups. Red means brighter. Blue means darker. A reversal means the erased centre got darker.',11.3,muted)
    export(f,'Deletion',1.5)

def rotations():
    stats=read('rotation_summary').set_index(['angle','model'])
    f=make(1638,1012)
    text(f,22,13,'Can the model tell two objects apart using light direction alone?',19.4,ink,True)
    text(f,22,54,'Identical camera readings, different assignments to lights. Each row shows the A − B amplitude difference after rotating the objects and the lights together.',11.6,muted)
    with np.load(RES/'pairs.npz') as images:
        for i,key in enumerate(ALL):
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
    text(f,22,974,'No paired examples or difference loss entered these fits. The two members of a pair run independently. All difference panels use the same colour scale.',11.25,muted)
    export(f,'Rotation',1.5)
if __name__=='__main__':
    for tag in NAMES:chart(tag)
    zoom();deletion();rotations()
