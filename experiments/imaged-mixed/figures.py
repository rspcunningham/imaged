"""Matched displays. All numeric scores are computed from floating point outputs."""
from common import *
from analyze import read
from sampling import crop,rect,white
from paper import make, text, pane, rule, panel, matplotlib, plt, ink,muted,gray,orange,teal,blue,effects
arms=['ref',*ARMS]
color={'ref':muted,'point0':'#566d83','point4':'#1262a5','alt0':'#60736f','alt4':'#007562'}
titles={'ref':'Ground truth','point0':'1×1','point4':'1×1 + difference','alt0':'Alternating','alt4':'Alternating + difference'}
def export(f,stem,large=1):
    f.savefig(RES/(stem+'.png'),dpi=96)
    if large>1:f.savefig(RES/(stem+'-full.png'),dpi=large*96)
    plt.close(f)
def images(tag):
    july=tag=='july'
    if july:
        raw=np.load(BASE.parent/'imaged-july-whole/observations.npy',mmap_mode='r')[0].astype('d')
        out={'ref':crop(raw,rect)/crop(raw,white).mean()}
        w=read('july').set_index('model').white
    else:out={'ref':(np.load(BASE.parent/'imaged-inverse-demo/target.npy').astype('d')/.55)**2}
    with np.load(RES/(tag+'.npz')) as data:
        for arm in ARMS:
            z=data[arm]
            out[arm]=(z[72:1372,224:1184].astype('d')**2/w[arm] if july else (z.astype('d')/.55)**2)
    return out
def heading(f,x,y,key,label=None,fs=13.8):
    rule(f,x,y+2,5,18,color[key])
    text(f,x+12,y,label or titles[key],fs,color[key],True)
def sheet(tag,title,stem):
    ims=images(tag)
    july=tag=='july';w=284;h=w*325/240 if july else w
    f=make(1524,h+196)
    text(f,24,14,title,18.2,ink,True)
    text(f,24,53,'97 captures   /   Ring 3 excluded   /   Equal mix of ordinary and paired examples   /   Each architecture starts from its own original checkpoint',11.6,muted)
    if july:vals=read('july').set_index('model')
    else:
        seed=int(tag.split('_')[-1]) if '_' in tag else 0
        df=read('charts');vals=df[df.seed==seed].set_index('model')
    for i,key in enumerate(arms):
        x=24+298*i
        heading(f,x,94,key,'Centre LED' if not i and july else None,13.1)
        if not i:desc='Single measured image' if july else 'Original object'
        else:
            r=vals.loc[key]
            desc=(f'Rim {r.rim:.1f}%     /     Bars {r.bf_strength:.3f}' if july else f'Rim {r.halo_percent:.1f}%     /     Error {r.finest_intensity_rmse:.3f}')
        text(f,x,120,desc,11.6,muted)
        a=panel(f,x,147,w,ims[key],1.30 if july else 1.70,interp='bilinear' if not i and july else 'hanning')
        if july:
            k=4 if i else 1
            ln=a.plot([(22-5*2.7/1.12)*k,(22+5*2.7/1.12)*k],[319*k]*2,color=ink,lw=2.5,solid_capstyle='butt')[0]
            ln.set_path_effects([effects.withStroke(linewidth=4.6,foreground='white')])
            a.text(22*k,314*k,'10 µm',fontsize=9.2,ha='center',va='bottom',color=ink,path_effects=[effects.withStroke(linewidth=2,foreground='white')])
    text(f,24,h+162,('Bars measure contrast at the finest spacing. July has no exact high-resolution target. Extra contrast can come from misplaced features.' if july else 'Error is intensity RMSE on the two finest triplets. Rim is excess brightness at plain edges. Every panel uses the same scale from zero to 1.7 times white.'),10.9,muted)
    export(f,stem,((960 if july else 576)/w) if stem not in ['Rotated','Nominal'] else 1)
def detail():
    f=make(1484,826)
    text(f,24,15,'The finest triplets and a plain edge',18.7,ink,True)
    text(f,24,55,'All columns use the same crops and tone scale. Each pair of model columns differs only in the training loss.',11.7,muted)
    rows=[images(tag) for tag in ('aligned_592300','spiral_923900','july')]
    for i,key in enumerate(arms):
        x=166+260*i
        heading(f,x,98,key,'Reference' if not i else None,12.2)
        for j in [0,1]:
            for pos,y in enumerate([341,470]):
                panel(f,x+124*pos,141+j*145,119,rows[j][key][y-32:y+32,460:524],1.7)
        s=4 if i else 1
        for y,l,t,w,h in [(446,94,215,30,18),(613,33,87,52,32)]:
            panel(f,x,y,243,rows[2][key][s*t:s*(t+h),s*l:s*(l+w)],1.7,interp='nearest' if i else 'bilinear')
    for y,a,b in [(179,'Rings 01','Group 9.3'),(325,'Spiral 01','Group 9.3'),(493,'July','Group 9.3'),(662,'July','Square edge')]:
        text(f,24,y,a,12.6,ink,True);text(f,24,y+24,b,11,muted)
    rule(f,24,425,1436,1)
    text(f,24,785,'Reference images show ground truth in simulation and the single centre exposure in July. The two simulation triplets have been placed side by side.',10.9,muted)
    export(f,'Details',1.5)
def pair_fig():
    data=np.load(RES/'pair_images.npz')
    f=make(1468,986)
    text(f,24,14,'Can the networks recover what changes between A and B?',18.3,ink,True)
    text(f,24,53,'The same 97 camera images enter both rows. Only the light assignments change. White in the bottom row indicates no change in the reconstruction.',11.7,muted)
    t=read('pair_summary').set_index('model')
    for i,key in enumerate(arms):
        x=145+i*262
        heading(f,x,103,key,fs=12.3)
        v=data['target' if key=='ref' else key][0]
        text(f,x,131,'True change 100%' if not i else f"Recovered {100*t.loc[key,'gain']:.3f}%",11.3,color[key])
        for j in [0,1]:panel(f,x,166+j*251,245,v[j],.94,.10,interp='bilinear')
        panel(f,x,685,245,v[0]-v[1],.27,-.27,interp='bilinear',cmap='RdBu_r')
    for y,title,sub in [(260,'Object A','Amplitude'),(512,'Object B','Amplitude'),(779,'A − B','Difference')]:
        text(f,24,y,title,12.7,ink,True);text(f,24,y+24,sub,11,muted)
    rule(f,922,95,1,840)
    text(f,24,947,'Images show the first held-out pair. Percentages measure the projected A − B response across all 128 test pairs. All five difference panels use identical limits.',10.8,muted)
    export(f,'Pairs',1.5)
def training():
    f=make(1438,532)
    text(f,24,16,'Mixed training   /   2,048 more updates',18.3,ink,True)
    text(f,24,53,'Each update sees four ordinary crops and both versions of two pairs. The curves show unweighted errors, so the two objectives can be compared.',11.7,muted)
    for j,(col,title) in enumerate([('ordinary_rmse','Ordinary image error'),('paired_rmse','Paired image error'),('difference_rmse','A − B error')]):
        x=91+474*j;text(f,x,139,title,12.3,ink,True)
        ax=pane(f,x,188,364,234)
        for i,key in enumerate(ARMS):
            t=read(key+'_train');t=t[t.step>=64]
            ax.plot(t.step,t[col],lw=2 if i%2 else 1.8,c=color[key],ls='-' if i%2 else '--',marker='o',ms=2.4)
            if not j:
                start=[32,284,592,911][i]
                line=pane(f,start,91,41,20);line.plot([0,1],[0,0],lw=2.3,c=color[key],ls='-' if i%2 else '--');line.set_axis_off()
                text(f,start+50,92,titles[key],11.2,color[key],True)
        ax.set_xticks([0,512,1024,1536,2048]);ax.set_xlim(-5,2080)
        ax.set_ylabel('Amplitude RMSE',labelpad=8)
        ax.grid(c=gray)
    text(f,24,481,'Each point covers a block ending at the indicated update. The first 16 updates are omitted for scale. The right panel uses a separate vertical scale.',10.8,muted)
    export(f,'Learning')
if __name__=='__main__':
    for tag,title,stem in [('july','July   /   Real chart, no retraining on July','July'),
           ('aligned_592300','Synthetic chart   /   Unseen ring setup 01','Rings'),
           ('spiral_923900','Synthetic chart   /   Unseen spiral layout 01','Spiral'),
           ('rotate_592312','Synthetic chart   /   Rotated array 13','Rotated'),
           ('nominal','Synthetic chart   /   Nominal microscope','Nominal')]:sheet(tag,title,stem)
    pair_fig();detail();training()

def learning_signal():
    old=__import__('pandas').read_csv(DIR/'results/validation.csv')
    f=make(1450,554)
    text(f,24,16,'When did the models start using direction?',18.6,ink,True)
    text(f,24,54,'Each validation point uses the same 32 pairs, separate from training and the final test. Dashed lines show the matched controls.',11.8,muted)
    for i,key in enumerate(ARMS):
        x=[52,325,684,996][i]
        a=pane(f,x,96,48,20);a.plot([0,1],[0,0],c=color[key],ls='-' if i%2 else '--',lw=2.4);a.set_axis_off()
        text(f,x+56,97,titles[key],11.3,color[key],True)
    for i,(col,title) in enumerate([('gain','Recovered A − B amplitude'),('skill','Reduction in squared A − B error')]):
        x=95+694*i
        text(f,x,149,title,13.2,ink,True)
        a=pane(f,x,196,577,233)
        a.axhline(1,lw=1,ls=':',color='#657c89')
        for j,key in enumerate(ARMS):
            d=read(key+'_validation')
            v=old.loc[(old.model==key[:-1])&(old.step==10000),col].iloc[0]
            a.plot([0,*d.step],[v,*d[col]],c=color[key],lw=2.35 if j%2 else 1.8,ls='-' if j%2 else '--',ms=6 if j%2 else 5,marker='o' if j<2 else 's')
        a.set_xticks([0,512,1024,1536,2048]);a.set_xlim(-40,2090)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=0))
        a.set_ylim(min(-.06,a.get_ylim()[0]),max(1.065,a.get_ylim()[1]))
        a.set_xlabel('Additional weight updates',labelpad=9);a.grid(c=gray)
    text(f,24,505,'A model that produces identical images for A and B scores 0% on both measures. Exact recovery scores 100%. The control curves may overlap.',10.9,muted)
    export(f,'Validation')
if __name__=='__main__':learning_signal()
