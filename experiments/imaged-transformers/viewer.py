from figures import *
import base64
def encode(a):
    z=np.rint(np.sqrt(a.clip(min=0))*100)
    assert z.max()<=255
    return dict(w=z.shape[1],h=z.shape[0],a=base64.b64encode(z.astype('u1').tobytes()).decode())
def build():
    data={};met={}
    for case,field in [('synthetic','s'),('july','j')]:
        data[field+'ref']=encode(arr(case)[0])
        tab=pd.read_csv(D/('synth_steps.csv' if field=='s' else 'july.csv'))
        for r in tab.itertuples():
            k=field+r.method+(str(r.step) if r.step else '')
            z=read('syn' if field=='s' else 'july',r.method,r.step)
            if field=='s':
                a=(z/.55)**2;metric=f'Bar error {r.finest_intensity_rmse:.3f}'
            else:
                a=crop(july_intensity(z),rect);metric=f'Modulation {r.bf_modulation:.3f}'
            data[k]=encode(a)
            met[k]=f'Rim {r.halo_percent:.1f}%   ·   '+metric
    assert len(data)==36 and len(met)==34
    html=(D/'viewer.in.html').read_text().replace('__DATA__',json.dumps(data)).replace('__METRICS__',json.dumps(met))
    (P/'FPM-comparison.html').write_text(html)
if __name__=='__main__':build()
