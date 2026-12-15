from model import *
def count(ops):
    mask=np.zeros((2*G,2*G),bool)
    for op in ops:
        for a,b in zip(op.block_index_y.numpy(),op.block_index_x.numpy()):
            mask[np.ix_(a,b)]=True
    return int(mask.sum())
r=[]
for f in [[train],[train,test]]:
    n=count(f)
    d=dict(leds=sum(len(m.weights_x) for m in f),pixels=G*G,real_camera_values=sum(len(m.weights_x) for m in f)*N*N,complex_samples=n,real_bound=2*n,nullity_lower=G*G-2*n)
    print(d,flush=True);r.append(d)
write('dimension',r)
fit=lambda n:torch.from_numpy(abs(np.load(HERE/f'fits/A/{n:04d}.npz')['object']))
pred=measure(truth)
print('Truth discrepancy',float((pred-y).abs().max()),flush=True)
out=[];info=[]
for n in [200,1000]:
    a=fit(n)
    diff=truth-a
    # Ray toward the original. Direct replays use the actual model, including known phase.
    z=a.detach().requires_grad_()
    p=render(z)
    obj=((p+.01).sqrt()-(y[:97]+.01).sqrt()).square().mean()
    grad,=torch.autograd.grad(obj,z)
    gn=lambda x:float(x.norm())
    def cos(a,b):return float((a*b).sum()/(a.norm()*b.norm()))
    slope=float((grad*diff).sum())
    info.append(dict(step=n,slope=slope,slope_over_loss=slope/float(obj.detach()),downhill_cos=cos(-grad,diff),gradient_norm=gn(grad),direction_norm=gn(diff)))
    print(info[-1],flush=True)
    for t in [0,.01,.1,.25,.5,.75,.9,.99,1]:
        x=(1-t)*a+t*truth
        train_err,held_err=loss(measure(x))
        rec=dict(step=n,t=t,train=float(train_err),test=float(held_err),**scores(x))
        out.append(rec)
        print(n,t,rec['train'],rec['test'],rec['halo'],rec['field_rmse'],flush=True)
write('paths',out);write('gradient',info)
# Two equal-amplitude changes in a blank area of the same chart. The envelope goes
# smoothly to zero. Check side effects on all 129 measured frames.
y0,x0=torch.meshgrid(torch.arange(G),torch.arange(G),indexing='ij')
patch=(x0>254)&(x0<316)&(y0>141)&(y0<244)
assert torch.all(truth[patch]==WHITE) and torch.all(phase[patch]==1)
env=(torch.sin((x0-254)*torch.pi/62)*torch.sin((y0-141)*torch.pi/103)).pow(6)*patch
vals=[]
for period in [32,16,12,9,8,6,4,3,2]:
    w=env*torch.cos((x0-285)*2*torch.pi/period)
    w=w*(1/w.norm())
    a=truth+w
    assert (a>0).all() and (a<1).all()
    y1=measure(a)
    unscaled=y1-y
    train_err,test_err=loss(y1)
    rec=dict(period=period,true_input_distance=float((a-truth).norm()),peak_amplitude_change=float(w.abs().max()),raw_rms=float(unscaled.square().mean().sqrt()),raw_max=float(unscaled.abs().max()),train=float(train_err),test=float(test_err))
    print(rec,flush=True); vals.append(rec)
    if period in [4,16]:np.save(D/f'period{period}.npy',a.numpy())
write('sensitivity',vals)
