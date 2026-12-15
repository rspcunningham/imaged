from paper import *
import sys,pandas as pd
sys.path.insert(0,str(P/'imaged-window'))
from sampling import LAYOUTS,bar_metrics,crop,rect,white
MODELS=['cnn','pixel','point','local','alt']
keys=['ref']+MODELS
def combine(key):
    original=pd.read_csv(PRE/'out'/(key+'.csv'))
    fresh=pd.read_csv(O/('alt_'+key+'.csv'))
    both=pd.concat([original[original.model.isin(MODELS)],fresh],ignore_index=True)
    return both

def analyze():
    row=pd.read_csv(O/'alt_july_raw.csv').iloc[0]
    july=dict(model='alt',rim=row.rim)
    image=np.load(O/'july_bars.npy').astype(float)**2/row.white
    for code,layout in LAYOUTS.items():
        bars=[b._replace(x=b.x+16-600,y=b.y+688-932) for b in layout.itertuples() if b.name.startswith('9.3')]
        results=[bar_metrics(image,b) for b in bars]
        for v in results:
            july[code+'_'+v['orientation']]=v['magnitude']
            july[code+'_phase_'+v['orientation']]=v['phase_error']
        july[code+'_strength']=np.mean([b['magnitude'] for b in results])
    real=pd.concat([pd.read_csv(PRE/'out/july.csv'),pd.DataFrame([july])]).set_index('model').loc[MODELS]
    real.to_csv(O/'july.csv')
    print(real.round(4).to_string())
    charts=combine('charts')
    assert len(charts)==165
    deletion=combine('deletion'); assert len(deletion)==320
    probes=combine('probes')
    scenes=combine('other')
    assert len(scenes)==160
    results=[];interventions=[];pairs=[]
    rng=np.random.default_rng(44317)
    for name,sub in [('rings',charts[charts.case.isin(['aligned','rotate'])]),('spirals',charts[charts.case=='spiral'])]:
        d=deletion[deletion.seed.isin(sub.seed)]
        obj=sub.copy()
        for c in ['before','removed','delta','deletion_error']:
            tab=d.assign(deletion_error=(d.delta-1).abs()).groupby(['model','seed'])[c].mean()
            obj[c]=tab.reindex(pd.MultiIndex.from_frame(obj[['model','seed']])).values
        obj['rim_error']=obj.halo_percent.abs()
        obj['true_rim_error']=(obj.planted_rim_percent-18).abs()
        obj['layout']=name
        results.append(obj)
        for col in ['finest_intensity_rmse','whole_amplitude_rmse','halo_percent','rim_error','true_rim_error','deletion_error']:
            pv=obj.pivot(index='seed',columns='model',values=col)
            for ref in ['point','local']:
                diff=(pv.alt-pv[ref]).to_numpy()
                interval=np.quantile(rng.choice(diff,size=(5000,len(diff))).mean(axis=1),[.025,.975])
                pairs.append(dict(layout=name,reference=ref,metric=col,difference=diff.mean(),lower=interval[0],upper=interval[1],alt_smaller=(diff<0).sum(),n=len(diff)))
        for m in ['point','local','alt']:
            val=obj[obj.model==m].set_index('seed').finest_intensity_rmse
            p=probes[probes.seed.isin(sub.seed)&(probes.model==m)]
            for test,z in p.groupby('probe'):
                change=z.set_index('seed').finest_intensity_rmse-val
                assert np.isfinite(change.values).all()
                interventions.append(dict(layout=name,model=m,probe=test,correct=val.mean(),perturbed=z.finest_intensity_rmse.mean(),increase=change.mean(),true_better=int((change>0).sum()),n=len(change)))
    frame=pd.concat(results)
    frame.to_csv(O/'per_setup.csv',index=False)
    summary=frame.drop(columns=['seed','case']).groupby(['layout','model']).mean()
    summary.to_csv(O/'chart_summary.csv')
    print(summary.round(4).to_string())
    pd.DataFrame(pairs).to_csv(O/'paired.csv',index=False)
    df=pd.DataFrame(interventions);df.to_csv(O/'coordinate_tests.csv',index=False)
    print(df[df.model=='alt'].round(5).to_string(index=False))
    newscenes=scenes.groupby('model')[['whole','interior']].mean().loc[MODELS]
    newscenes.to_csv(O/'scenes.csv');print(newscenes.round(5).to_string())
    ang=combine('other_direction')
    tests=ang.groupby(['model','probe'])[['correct','changed','penalty','prediction_change']].mean()
    tests.to_csv(O/'scene_angles.csv');print(tests.round(6).to_string())
    return real,charts

def image(label,key):
    if key=='ref':
        if label=='july':
            z=np.load(P/'imaged-july-whole/observations.npy',mmap_mode='r')[0].astype(float)
            return crop(z,rect)/crop(z,white).mean()
        return (np.load(P/'imaged-inverse-demo/target.npy').astype(float)/.55)**2
    before=PRE/'out'/(label+'.npz')
    path=before if key!='alt' and before.exists() else O/(label+'.npz')
    with np.load(path) as f:z=f[key]
    return (z.astype(float)*(2/np.iinfo(z.dtype).max))**2

def sheet(label,title,file,real,charts):
    july=label=='july';w=248;h=w*325/240 if july else w
    f=make(1596,191+h)
    text(f,24,16,title,18.4,ink,True)
    text(f,24,53,'97 captures   •   Frozen weights   •   Ring 3 excluded   •   Same field and intensity limits in every column',11.6,muted)
    seed=int(label.split('_')[-1]) if '_' in label else 0
    s=charts[charts.seed==seed].set_index('model')
    for i,m in enumerate(keys):
        x=24+i*(w+12);c=colors[m]
        rule(f,x,92,5,18,c)
        text(f,x+11,89,names[m] if i else ('Centre LED' if july else 'Ground truth'),13,c,True)
        if not i:desc='Single exposure' if july else 'Original object'
        elif july:desc=f"Rim {real.loc[m,'rim']:.1f}%    /    Bars {real.loc[m,'bf_strength']:.3f}"
        else:desc=f"Rim {s.loc[m,'halo_percent']:.1f}%    /    Error {s.loc[m,'finest_intensity_rmse']:.3f}"
        text(f,x,116,desc,10.8,muted)
        a=panel(f,x,141,w,image(label,m),1.3 if july else 1.7,interp='bilinear' if july and not i else 'hanning')
        if july:
            r=1 if not i else 4
            ln=a.plot([(22-5*2.7/1.12)*r,(22+5*2.7/1.12)*r],[319*r]*2,color=ink,linewidth=2.3,solid_capstyle='butt')[0]
            ln.set_path_effects([effects.withStroke(linewidth=4.1,foreground='white')])
            a.text(22*r,314*r,'10 µm',fontsize=9,ha='center',va='bottom',color=ink,path_effects=[effects.withStroke(linewidth=2,foreground='white')])
    text(f,24,h+157,'Bars measure contrast at the finest spacing. Strong contrast can include displaced stripes. July has no high-resolution reference.' if july else 'Error is intensity RMSE over the two finest triplets. Rim is excess brightness at plain edges. Both measures use clear white as the reference.',10.9,muted)
    save(f,file,(3 if july else 2) if file in ['Rings','Spiral','July'] else 1)

def details():
    f=make(1488,744)
    text(f,24,15,'The finest bars and a plain edge',18,ink,True)
    text(f,24,55,'All five models use the same captures. The reference is the true object for the simulations and the central exposure for July.',11.6,muted)
    for i,m in enumerate(keys):
        x=160+i*219
        text(f,x,99,names[m],12.7,colors[m],True)
        for j,tag in enumerate(('aligned_592300','spiral_923900')):
            im=image(tag,m)
            for q,y in enumerate((341,470)):
                panel(f,x+q*106,134+j*123,101,im[y-32:y+32,460:524],1.7)
        im=image('july',m); k=4 if i else 1
        for y,l,t,w,h in [(394,94,215,30,18),(538,33,87,52,32)]:
            panel(f,x,y,207,im[k*t:k*(t+h),k*l:k*(l+w)],1.7,interp='nearest' if i else 'bilinear')
    for y,a,b in [(158,'Rings 01','Group 9.3'),(280,'Spiral 01','Group 9.3'),(427,'July','Group 9.3'),(580,'July','Square edge')]:
        text(f,24,y,a,12,ink,True);text(f,24,y+24,b,11,muted)
    rule(f,24,375,1440,1)
    text(f,24,692,'The final model keeps one token per pixel and light for two rounds of attention before combining lights. All panels span 0 to 1.7 times clear white.',10.9,muted)
    save(f,'Details',1.5)
if __name__=='__main__':
    real,charts=analyze()
    for tag,title,file in [('july','July   /   Real microscope, no retraining','July'),('aligned_592300','Unseen microscope 01   /   Perturbed rings','Rings'),
      ('rotate_592312','Unseen microscope 13   /   Rotated array','Rotated'),('spiral_923900','Unseen spiral layout 01   /   No spiral training examples','Spiral'),
      ('nominal','Nominal microscope   /   Synthetic control','Nominal')]:sheet(tag,title,file,real,charts)
    details()
