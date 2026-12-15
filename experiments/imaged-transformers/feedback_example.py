from net import *
torch.set_num_threads(1)
p=Physics(360)
c=torch.from_numpy(np.load(P/'imaged-july-whole/network.npy'))
y=torch.from_numpy(np.load(P/'imaged-july-whole/observations.npy'))
j=16
assert rings[j]==4 and names[j]=='imG-04-01.npy'
with torch.no_grad():
    pred=p.render(c.to(torch.complex64),idx=slice(j,j+1))[0]
    grad=p.grad(c,y,24)
    r=torch.sqrt((y[j]+.01).clamp_min(0))-torch.sqrt((pred+.01).clamp_min(0))
    np.savez(D/'feedback.npz',led=j,amp=c.numpy(),prediction=pred.numpy(),measurement=y[j].numpy(),residual=r.numpy(),direction=-grad.real.numpy(),imag=grad.imag.numpy())
    print('sensor intensity',float(pred.mean()),float(y[j].mean()),'rms',float(r.square().mean().sqrt()),'grads',float(grad.real.std()),float(grad.imag.std()))
