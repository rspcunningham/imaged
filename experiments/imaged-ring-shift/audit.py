"""Direct 576² propagation and original PyTorch comparison for every geometry and gain treatment."""
from fit import *
def filetag(h):return [group(v) for v in h]
@torch.no_grad()
def audit(tag,mode,steps):
    src=np.load(ROOT/'data'/(tag+'.npz'))
    k=torch.from_numpy(src['k'])
    y=torch.from_numpy(src['observed'])[None]
    b=torch.from_numpy(src['offsets'])
    pu=torch.from_numpy(src['pupil'])[None]
    model=make(y[:,:97],k)
    fw=model.forward_model;test=testfw(model,k)
    a,phi,_=build()
    z=tt(a,phi)
    obs=torch.cat([raw_pred(fw,z,pu),raw_pred(test,z,pu)],dim=1)+b[None,:,None,None]
    err=(obs-y).abs().max().item()
    assert err<1e-6
    assert torch.equal(model.pupil(),pu)
    base=np.load(ROOT/'data'/'pos+000.npz')
    assert np.array_equal(src['observed'][rings!=2],base['observed'][rings!=2])
    assert np.array_equal(src['k'][:,rings!=2],base['k'][:,rings!=2])
    if tag!='pos+000':
        assert (np.linalg.norm(src['observed'][rings==2]-base['observed'][rings==2],axis=(1,2))>0).all()
    if mode=='truth':
        # Direct complex128 optical calculation, including subpixel intensities.
        q=np.arange(G)
        ii=np.r_[0:35,-35:0]
        full=np.zeros((G,G),complex)
        full[np.ix_(ii,ii)]=src['pupil']
        arr=[]
        for j in range(129):
            if tag!='pos+000' and rings[j]!=2:continue
            kx,ky=src['k'][:,j].astype(float)/4
            field=(a*np.exp(1j*phi.astype(float)))*np.exp(2j*np.pi*(kx*q[None,:]+ky*q[:,None]))
            spot=np.fft.ifft2(np.fft.fft2(field)*full)
            pix=(abs(spot)**2).reshape(N,4,N,4).mean((1,3))
            yy=src['observed'][j]-src['offsets'][j]
            rel=np.linalg.norm(pix-yy)/np.linalg.norm(pix)
            assert rel<.0001,(tag,j,rel)
            arr.append(dict(tag=tag,led=names[j],ring=rings[j],ref_error=rel,generator_max=err))
        return arr,[]
    checks=[];test_scores=[]
    for arm in ['known','free']:
        dst=ROOT/'results'/(tag+'_'+arm)
        ref=np.load(ROOT/'results'/'pos-100_known'/'0000.npz')['object']
        start=np.load(dst/'0000.npz')
        assert np.array_equal(start['object'],ref)
        assert np.array_equal(start['gains'],np.ones(97))
        gradient=json.loads((dst/'check.json').read_text())
        for n in steps:
            with np.load(dst/f'{n:04}.npz') as d:
                field=torch.from_numpy(d['object'])[None]
                g=torch.from_numpy(d['gains'])
                if arm=='known':assert torch.equal(g,torch.ones_like(g))
                # Forward uses a softplus for offsets even if frozen.
                bb=torch.nn.functional.softplus(torch.log(torch.expm1(b[:97])))
                logged=float(d['loss'])
                loss=float(exact(fw,(field,pu,g,bb),y[:,:97]))
                relative=abs(loss/logged-1)
                assert relative<.0001,(tag,n,loss,logged)
                unc=raw_pred(test,field,pu)[0]
                ky=y[0,97:]
                # Global complex scalar computed from training LED gains for gauge control.
                pred=unc+b[97:,None,None]
                l=(torch.sqrt(pred+.01)-torch.sqrt(ky+.01)).square().mean((1,2))
                # Also evaluate raw test measurements after correcting global object scale
                # using only the central 16 training gains, distinct from independent calibration.
                l2=(torch.sqrt(unc*g[:16].mean()+b[97:,None,None]+.01)-torch.sqrt(ky+.01)).square().mean((1,2))
                for i,fn in enumerate(names[97:]):
                    test_scores.append(dict(tag=tag,gain=arm,step=n,led=fn,ring=rings[i+97],held=float(l[i]),held_global=float(l2[i])))
                checks.append(dict(tag=tag,gain=arm,step=n,loss=loss,relative=relative,held=float(l.mean()),
                          max_grad_rel=max(gradient['relative_gradient_errors']),held_global=float(l2.mean())))
    return checks,test_scores
def save(file,rows):
    with (ROOT/'tables'/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--truth',action='store_true')
    p.add_argument('--h',type=float,nargs='+',default=[0,-1,1,-.5,.5])
    p.add_argument('--steps',type=int,nargs='+',default=[200,1000])
    args=p.parse_args()
    out=[];views=[]
    for t in filetag(args.h):
        s,v=audit(t,'truth' if args.truth else 'fitted',args.steps)
        print(t,'truth' if args.truth else 'fits',len(s),max(x['ref_error' if args.truth else 'relative'] for x in s),flush=True)
        if not args.truth:save('check_'+t+'.csv',s);save('test_'+t+'.csv',v)
        out.extend(s);views.extend(v)
    if args.truth:save('direct.csv',out)
if __name__=='__main__':main()
