"""Use prior frozen registrations for scoring only."""
from pathlib import Path
import csv,json,sys,time
import numpy as np,pandas as pd
from scipy.ndimage import map_coordinates
from scipy.fft import fft2
from local import score_local, boxes
from evaluate import view_score,amplitude
from arcs import scan
D=Path(__file__).resolve().parent
T=D/'tables'
W=np.s_[648:832,416:596]
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
LABELS=['Square','8.1 Y','8.6 Y']
GRID=np.arange(-25,36)
STEPS=(200,500,1000)
LAYOUTS={n:pd.read_csv(D/'evaldata'/f'{n}.csv') for n in ['bf','recon']}
freq=np.rint(np.fft.fftfreq(896)*896)
radii=np.hypot(freq[:,None],freq)
band=(radii>=40)&(radii<60)
def intensity(z):
    i=abs(z.astype(complex))**2
    return i/i[W].mean()
def profile(im,f,shift=0,scale=1):
    # Sample at subpixel locations along the normal to each triplet.
    u=np.arange(-125,126)/100
    v=np.linspace(-.6,.6,29)
    x,y=np.meshgrid(u*f.pitch*scale+shift,v*f.pitch*scale)
    if f.axis=='Y':x,y=y,x
    sample=map_coordinates(im,[y+f.y,x+f.x],order=1,mode='nearest')
    return u,sample.mean(0),sample
def bar_metrics(im,f,shift=0,scale=1):
    u,g,s=profile(im,f,shift,scale)
    # Mean over the inner half of each nominal dark stripe or bright gap.
    b0,g0,b1,g1,b2=[g[abs(u-x)<=.125].mean() for x in (-1,-.5,0,.5,1)]
    m0=g0-max(b0,b1)
    m1=g1-max(b1,b2)
    # Use exactly two cycles for quadrature and phase, without a fitted shift.
    valid=(u>=-1)&(u<1)
    phase=u[valid]*2*np.pi
    c,q=-2*np.mean(g[valid]*np.exp(1j*phase)).real,-2*np.mean(g[valid]*np.exp(1j*phase)).imag
    template=-np.cos(2*np.pi*u)
    corr=np.corrcoef(g,template)[0,1]
    pixels=s[:,valid]
    pixelcorr=np.corrcoef(pixels.ravel(),np.tile(template[valid],len(s)))[0,1]
    return dict(feature=f.name,group=int(f.name[0]),orientation=f.axis,
        pitch=f.pitch,cycles=896/f.pitch,bar0=b0,bar1=b1,bar2=b2,gap0=g0,gap1=g1,
        margin0=m0,margin1=m1,margin=min(m0,m1),ordered=int(min(m0,m1)>0),
        gaps=int(m0>0)+int(m1>0),gap_contrast=(m0+m1)/2,
        cosine=c,sine=q,magnitude=np.hypot(c,q),phase_error=abs(np.angle(c+1j*q,deg=True)),
        corr=corr,pixelcorr=pixelcorr)
arms=['B','G','A','S','GA','GS','AS','GAS']
labels={'B':'Base','G':'Gain','A':'Alignment','S':'Source','GA':'Gain + alignment','GS':'Gain + source',
        'AS':'Alignment + source','GAS':'All three','Old':'Historical'}
def calc_field(f):
    z=np.load(f)['object'].astype(complex)
    im=intensity(z)
    power=abs(fft2(z))**2/896**4/np.mean(abs(z[W])**2)
    out={'white':np.mean(abs(z[W])**2),'white_cv':im[W].std(),'band_rms':np.sqrt(power[band].sum()),'outer_rms':np.sqrt(power[(radii>=60)&(radii<82)].sum())}
    strip=[]; curves=[]
    for name,(a,b,y) in zip(LABELS,EDGES):
        c=im[y-25:y+36,a:b].mean(axis=1)
        i=25+np.argmax(c[25:39]);j=i+1+np.argmin(c[i+1:50])
        strip.append(dict(feature=name,halo=c[i]-1,trough=1-c[j],gap=j-i,local=c[i]/c[-10:].mean()-1))
        curves.append(c)
    out.update(pd.DataFrame(strip).drop(columns='feature').mean().to_dict())
    bars=[];profiles=[]
    for ref,frame in LAYOUTS.items():
        for obj in frame.itertuples():
            if not obj.name.startswith('9'):continue
            variants=[(0,1.)] if ref!='bf' else [(0,1.),(-2,1.),(2,1.),(0,.97),(0,1.03)]
            for shift,scale in variants:
                b=bar_metrics(im,obj,shift,scale)
                b['gaps05']=int(b['margin0']>.05)+int(b['margin1']>.05)
                bars.append(dict(registration=ref,shift=shift,scale=scale,**b))
            if ref=='bf': profiles.append(profile(im,obj)[1])
    frame=pd.DataFrame(bars).query('shift==0 and scale==1')
    for slot,filt in [('',frame[frame.registration=='bf']),('alt_',frame[frame.registration=='recon']),
                      ('fine_',frame[(frame.registration=='bf')&frame.feature.str.startswith('9.3')])]:
        for m in ['corr','pixelcorr','margin','gap_contrast','cosine','magnitude','phase_error','gaps','ordered','gaps05']:
            out[slot+m]=filt[m].sum() if m in ['gaps','ordered','gaps05'] else filt[m].mean()
    return out,strip,bars,np.stack(curves),np.stack(profiles)
def evaluate(f,include_held=True):
    dest=f.with_suffix('.metrics')
    if "--force" not in sys.argv and dest.exists() and dest.stat().st_mtime>max(f.stat().st_mtime,Path(__file__).stat().st_mtime):return
    k=int(f.parent.parent.name[-1]); arm=f.parent.name; n=int(f.stem)
    src=D/'inputs'/f'fold{k}'
    names=json.loads((src/'names.json').read_text())
    rings=np.array([int(led[4:6]) for led in names])
    obs=np.load(src/'observed.npy',mmap_mode='r')
    ratio=1./float(obs[0].max())
    init=dict(fold=k,arm=arm,step=n)
    extra,strips,bars,curves,profiles=calc_field(f)
    d=np.load(f)
    stats={**init,**extra,'loss':float(d['train_loss']),'radius':float(d['cutoff'].item())*896}
    if arm!='Old':
        trace=pd.read_csv(f.parent/'trace.csv').set_index('step').loc[n]
        for name in ('dx','dy','curve','width','rotation','r1','r2','r4','r5','r6'):stats[name]=float(trace[name])
        assert abs(trace.halo-stats['halo'])<2e-5
    g=d['gains'].astype(float)
    for j in (4,5,6):
        rel=g[rings[:97]==j]/np.exp(np.mean(np.log(g[:16])))
        stats[f'gm{j}']=np.exp(np.log(rel).mean())
        stats[f'sdlog{j}']=np.log(rel).std()
    print(k,arm,n,*(str(m)+'=%.4g'%stats[m] for m in ['halo','corr','gaps','fine_gaps','alt_gaps']),flush=True)
    if not include_held:return
    raw=np.load(f.with_suffix('.projection.npy'),mmap_mode='r')
    stats.update(json.loads(f.with_suffix('.check').read_text()))
    bf=rings[:16]
    axis=np.load(D/'evaldata'/f'old{k}.npy')[:16,0].T # same evaluation reference frame across all arm labels
    for rr in [1,2]:
        for slot,arr in [('observed',obs[:16]),('pred',raw[:16])]:
            v=scan(arr[bf==rr],axis[:,bf==rr])
            for key in ['dx','dy']:stats[f'{slot}{rr}_{key}']=v[key]
    stats['arc_err']=np.mean([np.hypot(stats[f'pred{rr}_dx']-stats[f'observed{rr}_dx'],stats[f'pred{rr}_dy']-stats[f'observed{rr}_dy']) for rr in (1,2)])
    leds=[]
    for i,led in enumerate(names[97:]):
        ring=int(led[4:6])
        y=obs[97+i].astype(float)*ratio
        p=raw[16+i].astype(float).clip(min=0)
        loc=score_local(p,y)
        pred=amplitude(p*loc['gain']+loc['offset'])
        meas=amplitude(y)
        v=view_score(p,y)
        r={**init,'filename':led,'ring':ring,'mse':v['mse'],'g9':loc['g9'],'g8':loc['g8'],'gain':loc['gain'],'offset':loc['offset']}
        for key0,sel in [('detail','g9'),('finest','g9e3')]:
            q=[box for tag,box in boxes.items() if tag.startswith(sel)]
            r[key0]=np.mean([(pred[w]-meas[w]).var() for w in q])
            r[key0+'_corr']=np.mean([np.corrcoef(pred[w].ravel(),meas[w].ravel())[0,1] if pred[w].std()>1.e-10 else 0. for w in q])
        leds.append(r)
    a=pd.DataFrame(leds)
    stats['held']=a.mse.mean()
    stats['bf_held']=a[a.ring<=2].mse.mean()
    stats['df_held']=a[a.ring>3].mse.mean()
    for m in ['g9','g8','detail','detail_corr','finest','finest_corr']:
        stats[m]=a[a.ring>3][m].mean()
    tmp=dest.with_suffix('.stage')
    tmp.write_text(json.dumps(dict(summary=stats,edges=strips,profiles=curves.tolist(),bar_profiles=profiles.tolist(),bars=bars,led=leds),default=lambda z:z.item()))
    tmp.replace(dest)
def collect():
    s=[];ed=[];ba=[];le=[];cv=[];bp=[]
    for file in sorted((D/'fits').glob('fold*/*/*.metrics')):
        z=json.loads(file.read_text())
        s.append(z['summary'])
        where={k:s[-1][k] for k in ['fold','arm','step']}
        ed.extend({**where,**v} for v in z['edges'])
        ba.extend({**where,**v} for v in z['bars'])
        le.extend(z['led'])
        for i,name in enumerate(LABELS):cv.append({**where,'feature':name,**dict(zip(GRID,z['profiles'][i]))})
        for i,values in enumerate(z['bar_profiles']):bp.append({**where,'feature':[x['feature'] for x in z['bars'] if x['registration']=='bf' and x['shift']==0 and x['scale']==1][i],**dict(enumerate(values))})
    for values,name in [(s,'runs'),(ed,'edges'),(ba,'bars'),(le,'led'),(cv,'profiles'),(bp,'bar_profiles')]:
        pd.DataFrame(values).to_csv(T/f'{name}.csv',index=False)
    print(pd.DataFrame(s).query('step==1000')[['fold','arm','halo','gaps','corr','gaps05','fine_gaps','alt_gaps','detail','held','arc_err']].round(6).to_string(index=False))
if __name__=='__main__':
    if '--collect' in sys.argv:collect()
    else:
        while True:
            for f in sorted((D/'fits').glob('fold*/*/[012]*.npz')):
                if '--quick' in sys.argv:evaluate(f,False)
                elif f.with_suffix('.check').exists():evaluate(f)
            if '--watch' not in sys.argv or len(list((D/'fits').glob('fold*/*/*.metrics')))==108:break
            time.sleep(15)
