"""Test Fourier edits on the fitted operator with frozen nuisance parameters."""
from fit import *
@torch.no_grad()
def run(tag,archived=False):
    d=np.load(ROOT/'data'/(tag+'.npz'))
    y=torch.from_numpy(d['observed']);k=torch.from_numpy(d['k'])
    m=make(y[None,:97],k);pu=m.pupil()
    tb=testfw(m,k)
    b=torch.from_numpy(d['offsets'])
    b[:97]=torch.nn.functional.softplus(torch.log(torch.expm1(b[:97])))
    a,p,meta=build()
    truth=a.astype(float)*np.exp(1j*p.astype(float))
    fq=np.fft.fftfreq(G)*896
    rb=np.rint(np.hypot(fq[:,None],fq[None,:]))
    x0,y0,x1,y1=WHITE_PATCH
    boxes=meta['squares']
    fields=[]
    def metrics(zz):
        v=abs(zz)**2
        v/=v[y0:y1,x0:x1].mean()
        peak=[];trough=[];bars=[];profiles=[]
        for box in boxes:
            if box['kind']!='plain':continue
            for dx,dy in [(1,0),(0,1),(-1,0),(0,-1)]:
                u=36+np.arange(-14,32)[:,None]
                w=np.arange(-22,23)[None,:]
                pr=v[box['cy']+dy*u+dx*w,box['cx']+dx*u-dy*w].mean(1)
                peak.append(pr[14:28].max()-1);trough.append(1-pr[26:39].min())
                profiles.append(pr)
        for bb in meta['bars']:
            if bb['group']!=9:continue
            x,y,r=bb['cx'],bb['cy'],int(1.5*bb['pitch'])
            win=np.s_[y-r:y+r+1,x-r:x+r+1]
            bars.append(np.mean((v[win]-(a[win]/.55)**2)**2)**.5)
        return dict(rim=np.mean(peak),trough=np.mean(trough),g9=np.mean(bars),mean_curve_peak=np.mean(profiles,0)[14:28].max()-1,
            rmse=np.mean((v-(a/.55)**2)**2)**.5,below_zero=(zz.real<0).mean(),
            over_one=(abs(zz)>1).mean(),**{f'peak{i}':v for i,v in enumerate(peak)})
    def raw(z):
        v=torch.from_numpy(z.astype('complex64'))[None]
        return torch.cat([raw_pred(op,v,pu)[0] for op in [m.forward_model,tb]],dim=0)
    from rendering import Render
    fast=Render(m,k,pu)
    for arm in ('known','free'):
        path=ROOT/'results'/(tag+'_'+arm)
        if archived:path=ROOT.parent/'imaged-synthetic'/'fits'/('B' if arm=='known' else 'C')
        for step in [200,1000]:
            c=np.load(path/f'{step:04d}.npz')
            z=c['object'].astype(complex)
            g=torch.ones(129);g[:97]=torch.from_numpy(c['gains'])
            # Map truth into the fit's gauge using the same least-squares scalar as the field comparison.
            alpha=np.vdot(z,truth)/np.vdot(z,z).real
            Z=np.fft.fft2(z);true_fft=np.fft.fft2(truth/alpha)
            for name in ['fitted','zero83','zero90','zero113','restore83','truth_low82']:
                if name=='fitted':vec=z
                elif name.startswith('zero'):vec=np.fft.ifft2(Z*(rb<int(name[4:])))
                elif name=='restore83':vec=np.fft.ifft2(np.where(rb>=83,true_fft,Z))
                else:vec=np.fft.ifft2(true_fft*(rb<83))
                v=fast(vec)
                if name=='fitted' and step==1000:
                    direct=raw(vec)
                    rel=((v-direct).norm(dim=(1,2))/direct.norm(dim=(1,2))).max().item()
                    assert rel<.0001,(rel,tag)
                    print(tag,arm,'max per-view prediction error',rel,flush=True)
                pred=torch.sqrt(v*g[:,None,None]+b[:,None,None]+.01)
                if name=='fitted':ref=pred
                res=(pred-torch.sqrt(y+.01)).square()
                if name=='fitted':
                    original=float(c['train'] if archived else c['loss'])
                    assert abs(float(res[:97].mean())/original-1)<1.e-4
                change=(pred-ref).square()
                record=dict(tag=tag,gain=arm,step=step,edit=name,train=float(res[:97].mean()),held=float(res[97:].mean()),
                    held_df=float(res[97:][rings[97:]>3].mean()),train_df=float(res[:97][rings[:97]>3].mean()),
                    delta_train=float(change[:97].mean()),delta_held=float(change[97:].mean()),
                    interior_train=float(res[:97,16:-16,16:-16].mean()),interior_held=float(res[97:,16:-16,16:-16].mean()),
                    delta_inner=float(change[:97,16:-16,16:-16].mean()),**metrics(vec))
                fields.append(record)
            print(tag,arm,step,flush=True)
    p=ROOT/'tables'/f'intervention_{tag}.csv' if not archived else Path('/tmp/angles/edit_archived.csv')
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(fields[0]));w.writeheader();w.writerows(fields)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archived',action='store_true')
    ap.add_argument('shifts',type=float,nargs='+')
    args=ap.parse_args()
    for h in args.shifts:run(group(h),args.archived)
