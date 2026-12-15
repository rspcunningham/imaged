"""Additional spatial localization of the same gradient test and derivative checks."""
from probe import *
def main(state):
    data=load_data(HERE/'measurement.npz')
    model,opt=setup(data,'A')
    yobs=data['observed'][:TRAIN]
    fw=model.forward_model
    pu=data['pupil'][None]
    b=data['offsets'][:TRAIN,None,None]
    g=data['gains'][:TRAIN,None,None]
    def loss(a):
        p=project(fw,(a*phase)[None],pu)[0]*g+b
        return (torch.sqrt(p+.01)-torch.sqrt(yobs+.01)).double().square().mean()
    d=np.full_like(x,9999)
    for box in chart['squares']:
        if box['kind']!='plain':continue
        d=np.minimum(d,np.maximum(abs(y-box['cy']),abs(x-box['cx']))-36)
    row01=(d==0)|(d==1)
    assert np.all(a0[row01]==WHITE)
    out=[];fd=[];per=[]
    for step in STEPS:
        ck=torch.load(state/f'{step:04d}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'])
        fit=torch.sigmoid(model.object.raw_amplitude[0]).detach()
        hp=halo(fit.numpy())
        at=(np.arange(12),hp)
        direct=torch.zeros_like(truth)
        direct[Y[at],X[at]]=1.
        assert direct.sum()==12*45 and not np.any(row01[Y[at],X[at]])
        v=direct.numpy().astype(bool)
        def correct(mask):
            return torch.where(torch.from_numpy(mask),truth,fit)
        def isolate(mask):
            return torch.where(torch.from_numpy(mask),fit,truth)
        cases={'A':fit,'B':correct(dark),'C':isolate(dark),'D':truth,
               'correct_01':correct(row01),'isolate_01':isolate(row01),
               'correct_dark_01':correct(dark|row01),
               'correct_local_dark_01':correct(plain|row01),
               'correct_inside2':correct((d==-1)|(d==-2)),
               'correct_12_13':correct((d==12)|(d==13))}
        for name,z in cases.items():
            a=z.clone().requires_grad_()
            m=loss(a)
            grad=torch.autograd.grad(m,a)[0].numpy()
            pv=getedge(grad)[at].mean(1)
            for i in range(12):
                per.append(dict(step=step,case=name,edge=i,peak_row=u[hp[i]],peak_descent=-pv[i]))
            out.append(dict(step=step,case=name,loss=float(m.detach()),peak_descent=-pv.mean(),peak_brighten_count=(pv<0).sum(),
                first_two_descent=-grad[row01].mean(),black_adjacent_descent=-grad[(d==-1)|(d==-2)].mean()))
            if name in ['A','B','C','correct_01','isolate_01']:
                h=.002
                num=float(loss(z+h*direct)-loss(z-h*direct))/(2*h*int(v.sum()))
                fd.append(dict(step=step,case=name,analytic=pv.mean(),central_difference=num,error=abs(num-pv.mean())))
                assert abs(num-pv.mean())<max(.02*abs(pv.mean()),1.5e-11),(step,name,num,pv.mean())
            print(step,name,round(-pv.mean()*1e9,5),(pv<0).sum(),round(float(-grad[row01].mean()*1e9),5),flush=True)
    csvout('localization',out);csvout('localization_edges',per);csvout('finite_difference',fd)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--state',type=Path,default=HERE/'states'/'A')
    main(ap.parse_args().state)
