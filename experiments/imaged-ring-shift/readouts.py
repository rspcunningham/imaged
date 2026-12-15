"""Pair intensity, complex-field, calibration and frequency measurements on the synthetic target."""
from chart_metrics import *
from scipy import ndimage as nd
from scipy.fft import fftfreq
from functools import lru_cache
R0=HERE
TAB=HERE/'tables'
Q=224*R
F=fftfreq(G)*Q
RF=np.hypot(F[:,None],F[None,:])
BIN=np.rint(RF).astype(int)
MAXQ=130
NATIVE=Q/G
ANN=[(0,25),(26,36),(37,46),(47,60),(37,60),(43,82),(61,82),(83,650)]
BASE=fft2(TRUE,norm='ortho')
PLAIN=[(e,xy) for e,xy in EDGES.items() if e[1]=='plain']
RINGS=np.array([int(s[4:6]) for s in json.loads((HERE/'split.json').read_text())['fit']])
assert len(PLAIN)==12 and len(RINGS)==97 and (RINGS!=3).all()
def radial(x):
    return np.bincount(BIN.ravel(),weights=x.real.ravel())
COUNTS=radial(np.ones_like(RF))
def fieldscale(z):
    return z*(np.vdot(z,TRUE)/np.vdot(z,z).real)
def white(z):
    raw=abs(z)**2
    return raw/raw[Y0:Y1,X0:X1].mean()
def blank_taper(guard):
    clear=(A==np.float32(W))&(P==0)
    dist=nd.distance_transform_edt(np.pad(clear,1,constant_values=False))[1:-1,1:-1]
    w=np.sin(.5*np.pi*np.clip((dist-guard)/12,0,1))**2
    assert np.all(T[w>0]>.99999)
    return w
@lru_cache(None)
def blank_basis(guard):
    w=blank_taper(guard)
    x=np.tile(np.linspace(-1,1,G),(G,1))
    B=np.stack([w,w*x,w*x.T]).reshape(3,-1)
    return w,B,np.linalg.inv(B@B.T)
def blank(im,guard):
    w,B,h=blank_basis(guard)
    part=(im*w).ravel()
    tmp=part-(h@(B@part))@B
    u=abs(fft2(tmp.reshape(G,G)))**2/(w*w).sum()
    return radial(u)/np.maximum(1,COUNTS)
def edge_masks(v):
    peak=np.zeros_like(v);dip=peak.copy();ref=peak.copy()
    ref[Y0:Y1,X0:X1]=1/ref[Y0:Y1,X0:X1].size
    for e,xy in PLAIN:
        p=edge_curve(v,xy)
        peak[tuple(xy[:,14+np.argmax(p[14:28]),:])]+=1/45/12
        dip[tuple(xy[:,26+np.argmin(p[26:39]),:])]+=1/45/12
    return peak-ref,peak-dip
def signed(im,mask):
    r=radial(fft2(im)*fft2(mask).conj())/(G*G)
    assert abs(r.sum()-(im*mask).sum())<1.e-8
    return r
def cent(v,a,b):
    f=np.arange(a,b+1)
    pos=v[f].clip(0)
    return (pos*f).sum()/max(pos.sum(),1.e-20)
def pspec(info,series,store):
    columns={}
    stats={}
    for label,y in series.items():
        # Common smoothing of per-July-field bins. Keep unsmoothed values.
        w=nd.gaussian_filter1d(y,2.)
        columns[label]=y[:MAXQ+1];columns[label+'_s']=w[:MAXQ+1]
        for suffix,q1,q2 in [('peak',10,112),('mid_peak',25,82)]:
            stats[label+'_'+suffix]=q1+w[q1:q2+1].argmax()
        stats[label+'_center']=cent(w,25,82)
        stats[label+'_37to60']=y[37:61].sum()
        stats[label+'_sum']=y.sum()
    for u in range(MAXQ+1):
        store.append(dict(**info,q=u,**{key:a[u] for key,a in columns.items()}))
    return stats
def power(z):
    f=fft2(fieldscale(z),norm='ortho')
    return {'estimate':radial(abs(f)**2),'truth':radial(abs(BASE)**2),
            'residual':radial(abs(f-BASE)**2),'coherent':radial(f*BASE.conj())}
def bands(freq,info,rows):
    for lo,hi in ANN:
        vals={k:v[lo:hi+1].sum() for k,v in freq.items()}
        if vals['truth']==0:continue
        rows.append(dict(**info,band=f'{lo}-{hi}',rms_ratio=np.sqrt(vals['estimate']/vals['truth']),
            projection=vals['coherent']/vals['truth'],relative_error=np.sqrt(vals['residual']/vals['truth']),
            cosine=vals['coherent']/np.sqrt(vals['estimate']*vals['truth'])))
def geom(tag,coverage):
    d=np.load(HERE/'data'/f'{tag}.npz')
    r=float(d['cutoff'])*Q
    k=np.linalg.norm(d['k'][:,:97].astype(float),axis=0)*224
    bf=RINGS<3
    assert np.array_equal(bf,k<r)
    f=np.arange(0,112.01,.01)[:,None]
    t=(f*f+k*k-r*r)/(2*np.maximum(f*k,1.e-9))
    hit=np.arccos(t.clip(-1,1))/np.pi
    b=hit[:,bf].sum(1);v=hit[:,~bf].sum(1)
    for i in range(0,len(f),10):coverage.append(dict(tag=tag,q=f[i,0],bright=b[i],dark=v[i]))
    return dict(tag=tag,radius=k[RINGS==2].mean(),pupil=r,boundary=r+k[bf].max(),outer_peak=f[v.argmax(),0],
        outer95_lower=f[v>.95*v.max()][0,0],outer95_upper=f[v>.95*v.max()][-1,0])
def getfit(tag,arm,n,archive=False):
    path=HERE/'results'/(tag+'_'+arm)/f'{n:04}.npz'
    if archive and not path.exists() and tag=='pos+000':
        path=HERE.parent/'imaged-synthetic'/'fits'/('B' if arm=='known' else 'C')/f'{n:04}.npz'
    if not path.exists():return None
    with np.load(path) as d:
        return d['object'].astype(complex),d['gains'].astype(float),float(d['train' if 'train' in d else 'loss'])
def single(tag,arm,n,rec,profiles,edges,bar_rows,bp):
    z,g,loss=rec
    name=tag+'_'+arm
    row=diagnostics(z,name,n,profiles,edges,bar_rows)
    current=edges[-len(EDGES):]
    e=[v for v in current if v['kind']=='plain']
    img=white(z)
    strips=np.stack([edge_curve(img,xy) for key,xy in PLAIN])
    pk=strips[:,14:28].argmax(1)
    dp=strips[:,26:39].argmin(1)+12
    for v,i,j,strip in zip(e,pk,dp,strips):
        v.update(trough_at=j,half_width=j-i,positive=np.maximum(strip[14:28]-1,0).sum())
    row.update(tag=tag,gain=arm,loss=loss,outer=g[16:].mean()/g[:16].mean(),peak_at=pk.mean(),trough_at=dp.mean(),
        gain_r4=g[RINGS==4].mean()/g[:16].mean(),gain_r5=g[RINGS==5].mean()/g[:16].mean(),gain_r6=g[RINGS==6].mean()/g[:16].mean(),
        gain_inner=g[:16].mean(),peak_true_white=(row['peak_plain']+1)*row['white']/W**2-1,
        period_pixels=2*(dp-pk).mean(),positive=np.maximum(strips[:,14:28]-1,0).sum(1).mean())
    freq=power(z)
    bands(freq,dict(tag=tag,gain=arm,step=n),bp)
    return row
def spectral(tag,arm,inputs,spec,stats,extra):
    zz={n:v[0] for n,v in inputs.items()}
    images={n:white(v) for n,v in zz.items()}
    mid=images[500] if 500 in images else images[200]
    masks=edge_masks(mid)
    for n in [200,500,1000,'delta']:
        if n=='delta':
            if 1000 not in images:continue
            im=images[1000]-images[200]
        elif n in images:im=images[n]-T
        else:continue
        s={f'blank{g}':blank(im,g) for g in (3,10,18,26)}
        s.update(rim=signed(im,masks[0]),contrast=signed(im,masks[1]))
        if n!='delta':
            s.update(power(zz[n]))
        info=dict(tag=tag,gain=arm,step=n)
        stats.append(dict(**info,**pspec(info,s,spec)))
        for mask_type,mask in zip(['rim','contrast'],masks):
            attr=s[mask_type]
            for lo,hi in ANN:
                extra.append(dict(**info,name=mask_type,band=f'{lo}-{hi}',effect=attr[lo:hi+1].sum(),total=attr.sum()))
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--tag')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--directory',type=Path,default=TAB)
    args=p.parse_args()
    dst=args.directory;dst.mkdir(exist_ok=True,parents=True)
    ts={key:[] for key in ['summary','geometry','coverage','profiles','edges','bars','bands','spectra','peaks','signed']}
    for path in sorted((HERE/'data').glob('pos*.npz'),key=lambda p:int(p.stem[3:])):
        tag=path.stem
        if args.tag and tag!=args.tag:continue
        geo=geom(tag,ts['coverage'])
        ts['geometry'].append(geo)
        for arm in ('known','free'):
            inputs={}
            for n in ([200,500,1000] if args.pilot else [0,50,100,200,400,500,750,1000]):
                data=getfit(tag,arm,n,args.pilot)
                if data is None:
                    assert args.pilot,(tag,arm,n)
                    continue
                if n in (200,500,1000):inputs[n]=data
                row=single(tag,arm,n,data,ts['profiles'],ts['edges'],ts['bars'],ts['bands'])
                ts['summary'].append(row)
                if n in [200,1000]:
                    print(tag,arm,n,'peak',round(row['peak_plain'],4),'half',round(row['period_pixels']/2,3),
                          'g9',round(row['g9_rmse'],4),'outer',round(row['outer'],4),flush=True)
            if inputs:spectral(tag,arm,inputs,ts['spectra'],ts['peaks'],ts['signed'])
    for k,v in ts.items():pd.DataFrame(v).to_csv(dst/(k+'.csv'),index=False)
    peaks=pd.DataFrame(ts['peaks'])
    print(peaks[['tag','gain','step','blank3_peak','blank10_peak','blank18_peak','blank26_peak','rim_peak','rim_center','contrast_peak','contrast_center']].round(2).to_string(index=False))
if __name__=='__main__':main()
