"""Data figures for simulated training scenes and the fixed test chart."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,PercentFormatter
from diversity import generate,FAMILIES
D=Path(__file__).resolve().parent
S=D.parent/'imaged-synthetic'
P=D.parent/'imaged-inverse'
ink='#153048';grey='#476277';red='#b94825';green='#007968';blue='#295f98';tan='#b17026';violet='#79539a'
grid='#dce6ec'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10.2,
 'axes.axisbelow':True,'grid.color':grid,'grid.linewidth':.85,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,'xtick.major.size':0,'ytick.major.size':0,'text.color':ink,'lines.solid_capstyle':'round','axes.labelpad':6})
def head(f,title,sub):
    f.text(.035,.957,title,va='top',weight='bold',size=17.8)
    f.text(.035,.887,sub,va='top',color=grey,size=10.6)
def save(f,name):
    f.savefig(D/f'{name}.png',dpi=186)
    f.savefig('/tmp/big-'+name+'.png',dpi=80)
    plt.close(f)
def field(name):
    if name=='truth':return np.load(S/'truth.npz')['amplitude']
    if name=='original':return abs(np.load(S/'fits/A/1000.npz')['object'])
    if name=='smooth':return np.load(S/'experiment2/fits/smooth_dg/1000.npy')
    if name=='pilotgd':return np.load(P/'dg_1000.npy')
    return np.load(D/f'{name}.npy')
def training():
    f=plt.figure(figsize=(12.8,7.8))
    head(f,'The expanded training set','2,048 simulated scenes    /    256 per family    /    The first image from each family, displayed at a common scale')
    for i,label in enumerate(['Disks and boxes','Fine lines','Curved filaments','Repeated stripes','Graded opacity','Textured objects','Overlapping forms','Mixed patterns']):
        left=.035+.235*(i%4)
        y=.483-.37*(i//4)
        a=f.add_axes([left,y,.217,.322])
        a.imshow(generate(i)[0]**2,cmap='gray',vmin=0,vmax=.54,interpolation='antialiased')
        a.axis('off')
        f.text(left+.1085,y-.033,label,weight='bold',size=11,ha='center')
    f.text(.035,.019,'The generator varies brightness, phase, edge softness and real rims. Repeated stripes have 2 or 4–7 lines at random angles and spacings.',color=grey,size=9.9)
    save(f,'training')
training_view=[('Target','truth',ink),('80  ·  2k','pilot',red),('2,048  ·  2k','large2',blue),('80  ·  10k','pilot10',violet),('2,048  ·  10k','large10',green)]
refined_view=[('Target','truth',ink),('Smooth + GD','smooth',blue),('80 + GD','pilot10gd',violet),('2,048 alone','large10',tan),('2,048 + GD','large10gd',green)]
def read(f):
    return pd.read_csv(D/(f+'.csv'))
def crop(a,img):
    a.imshow(img,cmap='gray',vmin=0,vmax=1.70,interpolation='nearest',aspect='equal')
    a.axis('off')
def comparison(view=training_view,name='comparison'):
    primary=name=='comparison'
    if primary:view=view[:2]+[('80 new','subset2',tan)]+view[2:]
    f=plt.figure(figsize=(15.05 if primary else 13.1,8.55))
    if primary:
        head(f,'Can the learned inverse recover the finest bars without a halo?','One held-out synthetic chart    /    97 simulated camera views    /    Ring 3 excluded    /    Same network architecture, with no subsequent fitting')
    else:
        head(f,'What changes after fitting the camera images?','Both networks trained for 10,000 updates. GD adds 1,000 gradient steps using the known simulated phase. The smooth start uses no network.')
    for i,(label,detail) in enumerate([('Plain edge','No rim'),('Bright rim','18% peak'),('Finest bars','Group 9.3')]):
        y=.656-.155*i
        f.text(.032,y,label,size=11.2,weight='bold')
        f.text(.032,y-.031,detail,size=9.7,color=grey)
    if primary:
        f.text(.032,.801,'Training set',weight='bold',size=11)
        f.text(.032,.766,'Updates',size=10,color=grey)
    for j,label in enumerate(['False halo','Bright rim','Gaps found','Bar error']):
        f.text(.032,.231-j*.044,label,size=10.8,color=grey)
    pitch=(.84/6 if primary else .166)
    w=pitch-.010
    for i,(title,key,color) in enumerate(view):
        x=(.133 if primary else .148)+pitch*i
        if primary:
            title=['Target','80 original','80 new','2,048 new','80 original','2,048 new'][i]
            lbl=['—','2,000','2,000','2,000','10,000','10,000'][i]
            f.text(x+w/2,.766,lbl,weight='bold',size=10.6,ha='center',color=color)
        f.text(x+w/2,.801 if primary else .77,title,size=12,weight='bold',ha='center',color=color)
        img=(field(key)/.55)**2
        for j,data in enumerate([img[43:107,18:126],img[43:107,157:265],np.concatenate([img[316:366,465:519],img[445:495,465:519]],axis=1)]):
            a=f.add_axes([x,.607-.155*j,w,.144])
            crop(a,data)
            if j==2:a.axvline(53.5,color='white',lw=2)
        m=read('score_'+key).iloc[0]
        for j,t in enumerate([f'{m.halo:.1%}',f'{m.planted:.1%}',str(m.finest_passes)+' / 4',f'{m.finest_rmse:.3f}']):
            f.text(x+w/2,.231-j*.044,t,ha='center',color=color,size=11.9,weight='bold')
    f.text(.032,.049,'Each gap must be brighter than both neighboring bars. Bar error is intensity RMSE for the two finest patterns, with true white set to 1.',size=10.1,color=grey)
    f.text(.032,.019,'All crops share one brightness scale. Halo and rim values average the peak above reconstructed white across 12 and 8 edges, respectively.',size=10.1,color=grey)
    save(f,name)
def profiles(view=training_view):
    f=plt.figure(figsize=(12.6,8.7))
    head(f,'Recovered intensity across the edges and finest bars','A value of 1 is the true white level everywhere. Each edge curve averages multiple aligned edges. The bottom plots cross the middle of the bars.')
    for j,(title,key,c) in enumerate(view):
        a=f.add_axes([.066+j*.182,.825,.035,.018])
        a.plot([0,1],[.5,.5],lw=2,ls='--' if j==0 else '-',color=c)
        a.axis('off')
        f.text(.108+j*.182,.833,title,color=c,weight='bold',va='center',size=10.4)
    for i,label in enumerate(['Plain edge','Real bright rim','Finest vertical bars','Finest horizontal bars']):
        x=.072+.481*(i%2)
        y=.512-.399*(i//2)
        f.text(x,y+.262,label,weight='bold',size=12)
        a=f.add_axes([x,y,.407,.238])
        a.grid(axis='y')
        a.axhline(1,color=grey,lw=.7,ls=':')
        ymax=1.51
        for title,key,c in view:
            if i<2:
                t=read('edges_'+key)
                t=t[t.kind==['plain','real'][i]].groupby('position').intensity.mean()
                a.set_xlim(-5,20);a.set_xticks([-5,0,4,7,10,15,20])
            else:
                t=read('profiles_'+key)
                t=t[(t.feature==9.3)&(t.axis==['X','Y'][i-2])].set_index('position').intensity
                a.set_xlim(-21,21);a.set_xticks([-20,-15,-10,-5,0,5,10,15,20])
            ymax=max(ymax,max(t)+.05)
            if key=='truth':
                a.step(t.index,t,where='mid',color=c,ls='--',lw=1.7)
            else:a.plot(t.index,t,color=c,lw=2.35 if key=='large10' else 1.7,alpha=1 if key=='large10' else .9)
        a.set_ylim(-.02,ymax);a.set_yticks(np.arange(0,ymax,.25))
        a.set_xlabel('Pixels from first white pixel' if i<2 else 'Pixels from middle bar')
        if i%2==0:a.set_ylabel('Intensity')
    f.text(.035,.018,'Group 9.3 has three black bars and two white gaps per direction. Zero on the horizontal axis of each bottom plot is the center of a black bar.',size=9.8,color=grey)
    save(f,'profiles')
def deletion(view=training_view):
    f=plt.figure(figsize=(13.1,7.55))
    head(f,'Does the network notice a missing bar?','Each pair shows the original and a second simulation with only the middle bar removed. The numbers give the brightness at its location, with white set to 100%.')
    for j,lab in enumerate(['Vertical','Horizontal']):
        y=.535-.351*j
        f.text(.035,y+.097,lab+' bars',weight='bold',size=11.2)
        f.text(.035,y+.057,'Group 9.3',size=9.6,color=grey)
        f.text(.035,y-.047,'Middle position',size=10,color=grey)
    for i,(title,name,c) in enumerate(view):
        x=.149+i*.165
        f.text(x+.077,.80,title,ha='center',weight='bold',color=c,size=12)
        for j,d in enumerate(['X','Y']):
            y=.535-.351*j
            img=(field(name)/.55)**2
            if name=='truth':
                other=img.copy()
                target=next(b for b in json.loads((S/'chart.json').read_text())['bars'] if b['group']==9 and b['element']==3 and b['axis']==d)
                v,u=np.indices(img.shape)
                u-=target['cx'];v-=target['cy']
                if d=='Y':v,u=u,v
                sel=(abs(u)<target['pitch']/4)&(abs(v)<target['pitch']*1.25)
                assert img[sel].max()<1.e-6
                other[sel]=1
                on,off=0,1
            else:
                other=(field(name+'_removed_'+d)/.55)**2
                z=read('deleted_'+name)
                b=z[(z.feature==9.3)&(z.axis==d)].iloc[0]
                on,off=b.middle_present,b.middle_absent
            for k,(inp,value) in enumerate([(img,on),(other,off)]):
                cx=x+.080*k
                cy=[341,470][j]
                a=f.add_axes([cx,y,.074,.183])
                crop(a,inp[cy-26:cy+27,466:519])
                f.text(cx+.037,y+.191,['Original','Erased'][k],ha='center',size=9.6,color=grey)
                f.text(cx+.037,y-.047,f'{value:.1%}',ha='center',weight='bold',color=c,size=11.4)
    f.text(.035,.049,'The predicted middle should move from black to white while the outer bars stay black. Each orientation is tested separately. All crops use the same intensity scale.',color=grey,size=9.5)
    save(f,'deletion')
def chart():
    f=plt.figure(figsize=(14.25,6.3))
    head(f,'The full 576 × 576 synthetic chart','The middle and right columns are direct network outputs at 10,000 updates. The phase-only square in the second row should be invisible in intensity.')
    for i,(label,key,c) in enumerate([('True intensity','truth',ink),('80 scenes','pilot10',violet),('2,048 scenes','large10',green)]):
        x=.032+.316*i
        f.text(x+.15,.781,label,color=c,size=11.8,ha='center',weight='bold')
        a=f.add_axes([x,.077,.30,.68])
        crop(a,(field(key)/.55)**2)
    f.text(.035,.027,'The chart includes hard edges, bright rims, phase changes and five bar sizes. True white appears gray to keep brighter features visible.',size=10,color=grey)
    save(f,'chart')
def paired():
    f=plt.figure(figsize=(12.6,6.1))
    head(f,'What brightness actually follows the added rim?','The same eight edges are simulated twice. Only the 18% bright rim changes. The network sees each set of camera images separately.')
    z=read('paired_rims')
    for i in range(2):
        x=.074+i*.475
        a=f.add_axes([x,.238,.411,.445])
        f.text(x,.759,['Intensity at the same edges','Change when the real rim is added'][i],weight='bold',size=12)
        a.grid(axis='y')
        if i==0:
            t=z[z.method=='large10']
            a.plot(t.position,t.with_rim,lw=2.4,c=green,label='2,048 / 10k, rim')
            a.plot(t.position,t.without_rim,lw=2,c=blue,label='2,048 / 10k, plain')
            t=z[z.method=='truth']
            a.step(t.position,t.with_rim,where='mid',lw=1.7,c=ink,ls='--',label='Target, rim')
            a.axhline(1,c=grey,lw=1.0,ls=':',label='Target, plain')
            a.set_ylim(.54,max(1.36,z[z.method=='large10'].with_rim.max()+.04))
            a.set_ylabel('Intensity relative to white')
        else:
            for label,key,c in training_view:
                t=z[z.method==key]
                a.plot(t.position,t.differential,c=c,ls='--' if key=='truth' else '-',lw=2.4 if key=='large10' else 1.75,label=label)
            a.set_ylim(min(-.10,z.differential.min()-.02),max(.24,z.differential.max()+.02))
            a.yaxis.set_major_formatter(PercentFormatter(1,0))
            a.set_ylabel('Added intensity relative to white')
        a.set_xlim(0,20)
        a.set_xticks([0,2,4,7,10,13,16,20])
        a.axvline(7,color=grey,lw=.9,ls=':')
        a.set_xlabel('Pixels from first white pixel')
        a.legend(frameon=False,ncol=2 if i==0 else 3,bbox_to_anchor=(0,-.295,1,.06),loc='upper left',borderaxespad=0,mode='expand',fontsize=9.1)
    save(f,'rims')
if __name__=='__main__':
    paired()
    training()
    comparison()
    comparison(refined_view,'refinement')
    profiles()
    deletion()
    chart()
