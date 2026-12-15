"""Check the window gradients without differencing nearly equal float32 losses.
Analytic Fourier derivative for a moving direction uses 2 pi i x times the object."""
from solve import *
def compare(f):
    fit=Fit(0,f)
    torch.manual_seed(3)
    with torch.no_grad():
        fit.obj.phase.normal_(0,.25)
        fit.coeff.normal_(0,.15)
        fit.pupil.phase_coeffs.normal_(0,.08)
    v=fit.values()
    ell,grad=fit.eng(v)
    z,p,g,b,d=v
    est=grad[-1]
    actual=torch.zeros_like(d)
    x=2j*torch.pi*(torch.arange(G)-G//2)/G
    zz=z.detach()
    for start in range(0,M,12):
        sl=slice(start,min(start+12,M))
        q=d.detach()[sl]
        kx,ky=q.reshape(-1,2).T/G
        fw=FPMForwardModel(W,kx,ky)
        F=fw.windowed_spectra(zz[None],slice(None)).requires_grad_()
        filt=F*p.detach()[None,None]
        pred=fw.capture_intensity(filt)[0].view(len(q),q.shape[1],N,N).mean(1)
        err=loss(fit.y[sl],pred,g.detach()[sl],b.detach()[sl])*(len(q)/M)
        a=torch.autograd.grad(err,F)[0]
        for j,u in enumerate((x[None,:],x[:,None])):
            derivative=fw.windowed_spectra((zz*u)[None],slice(None))
            actual[sl,:,j]=(a.conj()*derivative).real.sum((-1,-2)).reshape(q.shape[:2])
    out=dict(arm=f,direction=float((actual-est).norm()/actual.norm()))
    vars={'rotation':fit.rot,'radii':fit.rinner}
    if fit.mix:vars['width']=fit.width
    for key,theta in vars.items():
        g0,g1=[torch.autograd.grad(d,theta,gr,retain_graph=True)[0] for gr in (actual,est)]
        out[key]=float((g0-g1).norm()/g0.norm())
        out[key+'_torch']=g0.tolist()
        out[key+'_fast']=g1.tolist()
    print(out,flush=True)
    return out
if __name__=='__main__':
    (D/'tables'/'analytic_checks.json').write_text(json.dumps([compare(arm) for arm in ['B','GAS']],indent=2))
