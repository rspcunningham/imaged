"""Gradient tests in physically active pupil directions and all other trained variables."""
from solve import *
def relative(a,b):return float((a-b).norm()/b.norm().clamp_min(1.e-12))
def check(f):
    fit=Fit(0,f)
    torch.manual_seed(3)
    with torch.no_grad():
        fit.obj.phase.normal_(0,.25)
        fit.coeff.normal_(0,.15)
        fit.pupil.phase_coeffs.normal_(0,.08)
    v=fit.values()
    ell,grad=fit.eng(v)
    z,p,g,b,d=v
    exact=loss(fit.y,render(z,p,d.detach(),20),g,b)
    params={'amplitude':fit.obj.raw_amplitude,'phase':fit.obj.phase,'pupil_phase':fit.pupil.phase_coeffs,
            'pupil_amplitude':fit.pupil.raw_amplitude_coeffs,'pupil_cutoff':fit.pupil.pupil_cutoff_logit,
            'gain':fit.coeff,'background':fit.bg.raw_backgrounds}
    if fit.align:params['alignment']=fit.shift
    ref=torch.autograd.grad(exact,list(params.values()),retain_graph=True)
    adj=torch.autograd.grad(v,list(params.values()),grad,retain_graph=True)
    result=dict(arm=f,relative_loss=abs(float(exact.detach())/ell-1),**{name:relative(a,b) for name,a,b in zip(params,adj,ref)})
    assert max(a for k,a in result.items() if k!='arm')<.0006,result
    # Derivatives with respect to the moving Fourier windows.
    for name,param in [('radii',fit.rinner),('rotation',fit.rot)]+([('source',fit.width)] if fit.mix else []):
        h=torch.autograd.grad(d,param,grad[4],retain_graph=True)[0]
        num=[]
        with torch.no_grad():
            base=param.clone()
            for i in range(base.numel()):
                delta=torch.zeros_like(base);delta.view(-1)[i]=1
                eps=.002 if name!='rotation' else .001
                def trial(a):
                    param.copy_(base+delta*a)
                    return fit.eng(fit.values())[0]
                num.append((trial(eps)-trial(-eps))/(2*eps))
                param.copy_(base)
        result[name]=relative(h,torch.tensor(num).reshape_as(h))
        result[name+'_analytic']=h.view(-1).tolist();result[name+'_numeric']=num
    print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':
    checks=[check(c) for c in ['B','GAS']]
    (D/'tables'/'gradient_checks.json').write_text(json.dumps(checks,indent=2))
