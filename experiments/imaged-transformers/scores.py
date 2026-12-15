"""Read-only evaluation of the two chart tests."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
D=Path(__file__).resolve().parent
P=D.parent
J=P/'imaged-july-whole'
F=P/'imaged-july-factorial'
DEMO=P/'imaged-inverse-demo'
sys.path[:0]=[str(F),str(J),str(DEMO)]
from metrics import LAYOUTS,bar_metrics,EDGES,LABELS
from plot import crop,white,rect
from score import calibrate,amplitude
from score_chart import score
from straightness import straight
from scipy.ndimage import maximum_filter
methods=['cnn','iter','cold']
def read(key,k,t=8):
    s='' if k=='cnn' else '_'+str(t)
    return np.load(D/f'{key}_{k}{s}.npy').astype(float)
def july_intensity(z):
    im=z**2
    return im/crop(im,white).mean()
def scene_scores():
    rows=[];detail=[];curves=[];synth=[]
    for k in methods:
        for t in ([0] if k=='cnn' else range(1,9)):
            tag=dict(method=k,step=t)
            syn=read('syn',k,t)
            synth.append(dict(**tag,**score(syn)))
            z=read('july',k,t)
            assert syn.shape==(576,576) and z.shape==(1440,1440)
            im=july_intensity(z)
            # same 3 edge strips as the small field, translated by the crop origin
            peaks=[]
            for label,(u,v,y) in zip(LABELS,EDGES):
                x1,x2,y=u+16,v+16,y+688
                p=im[y-25:y+36,x1:x2].mean(1)
                peaks.append(100*(p[25:39].max()-1))
                for x,I in zip(range(-25,36),p):
                    curves.append(dict(**tag,edge=label,x=x,intensity=I))
            m=dict(**tag,halo_percent=float(np.mean(peaks)),rim_square=peaks[0],rim_g81=peaks[1],rim_g86=peaks[2],white_cv=crop(im,white).std())
            for name,layout in LAYOUTS.items():
                bar=[]
                for b in layout.itertuples():
                    if b.axis not in ['X','Y']:continue
                    f=b._replace(x=b.x+16,y=b.y+688)
                    a=bar_metrics(im,f)
                    a.pop('cycles')
                    if b.name.startswith('9.'):
                        for k1,v1 in straight(im,f).items():
                            if k1 in ('bend_rms','stripe_fit','phase_consistency','center'):a[k1]=v1
                    detail.append(dict(**tag,placement=name,**a))
                    if a['feature'].startswith('9.3'):bar.append(a)
                q=pd.DataFrame(bar)
                m[name+'_gaps']=q.gaps.sum()
                m[name+'_modulation']=q.magnitude.mean()
                m[name+'_position']=q.phase_error.mean()
                m[name+'_bend']=q.bend_rms.mean()
                m[name+'_stripe_fit']=q.stripe_fit.mean()
            rows.append(m)
    for fname,tab in [('july',rows),('july_bars',detail),('july_edges',curves),('synth_steps',synth)]:
        pd.DataFrame(tab).to_csv(D/(fname+'.csv'),index=False)
    print(pd.DataFrame(synth).round(5).to_string(index=False))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    ref=pd.read_csv(P/'imaged-network-audit/modulation.csv')
    orig=ref[(ref.method=='network')&(ref.placement=='bf')&(ref.element==9.3)].magnitude.mean()
    assert abs(rows[0]['bf_modulation']-orig)<1.e-4
    v=pd.read_csv(D/'independent.csv')
    print(v.groupby('method')[['rmse','interior']].mean())
    assert v.scene.nunique()==16 and len(v)==48
    a=v.pivot(index='scene',columns='method',values='interior')
    print('Better interior counts',a.lt(a.cnn,axis=0).sum())
def held_scores():
    meta=json.loads((DEMO/'split.json').read_text())
    assert len(meta['withhold'])==32 and set(meta['withhold']).isdisjoint(set(meta['fit']))
    # Calibrate the brightness and offset of each reserved view only in the
    # outer region, with all scoring pixels at least 12 pixels from it.
    i,j=np.indices((360,360))
    score_mask=(i>=156)&(i<332)&(j>=51)&(j<307)
    support=~maximum_filter(score_mask,size=25,mode='constant',cval=True)
    assert not np.any(support & score_mask)
    layout=json.loads((F/'mtf_template.json').read_text())
    boxes=[]
    for item in layout['bar_rois']:
        if item['group']==9 and item['element']==3:
            r=item['rect']
            sl=np.s_[r['y0']-76:r['y1']-76,r['x0']-396:r['x1']-396]
            assert score_mask[sl].all()
            boxes.append(sl)
    assert len(boxes)==2
    ratio=4174222.25/2800000
    obs=np.load(D/'held_july.npy').astype(float)*ratio
    per=[]
    for k in methods:
        pred=np.load(D/f'predict_{k}.npy').astype(float).clip(min=0)
        assert obs.shape==pred.shape==(32,360,360)
        for n,(a,b) in enumerate(zip(pred,obs)):
            g,h=calibrate(a[support],b[support],True)
            e=amplitude(g*a+h)-amplitude(b)
            fname=meta['withhold'][n]
            per.append(dict(method=k,filename=fname,ring=int(fname[4:6]),gain=g,offset=h,mse=(e[score_mask]**2).mean(),fine=np.mean([e[sl].var() for sl in boxes])))
    frame=pd.DataFrame(per)
    frame.to_csv(D/'held_views.csv',index=False)
    summary=[]
    for k in methods:
        a=frame[frame.method==k]
        b=a[a.ring>3]
        assert len(b)==27
        summary.append(dict(method=k,held32_mse=a.mse.mean(),held27_fine=b.fine.mean()))
    table=pd.DataFrame(summary)
    print(table.to_string(index=False))
    table.to_csv(D/'held.csv',index=False)
if __name__=='__main__':
    scene_scores();held_scores()
