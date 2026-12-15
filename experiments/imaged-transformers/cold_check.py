"""Does the eight-step reverse path add value beyond one clean prediction?"""
from infer import *
@torch.no_grad()
def direct(phys,y,c,model):
    sx=pack(c)[None]
    gy=phys.grad(c,y,24 if len(c)>576 else 97)
    g=pack(gy.real)[None]
    h=model.condition(sx,g,pack(gy.imag)[None],(((y.clamp_min(0)+.01).sqrt()-back.mu[0])/back.scale[0])[None])
    pr=transform(model,'cold',sx,sx,g,h,torch.tensor([T]))
    return F.pixel_shuffle(pr,4)[0,0]
@torch.no_grad()
def check():
    h=sha(D/'cold.pt')
    ph=Physics(144)
    m=load('cold')
    y=torch.from_numpy(np.load(DEMO/'views.npy'))
    c=back(y[None])[0]
    direct_out=direct(ph,y,c,m)
    z=sample(m,'cold',ph,y,c)
    print('chart direct estimate',score(direct_out.numpy()))
    print('chart final sample',score(z[-1].numpy()))
    np.save(D/'cold_direct.npy',direct_out.numpy())
    np.save(D/'cold_replay.npy',z[-1].numpy())
    rows=[]
    for i in range(50000,50016):
        a,p=generate(i)
        truth=torch.from_numpy(a)
        y=ph.render(truth*torch.exp(1j*torch.from_numpy(p)))
        c=back(y[None])[0]
        pred=direct(ph,y,c,m)
        e=(pred-truth).square()
        rows.append(dict(scene=i,direct_rmse=float(e.mean().sqrt()),direct_interior=float(e[24:-24,24:-24].mean().sqrt())))
    write('cold_direct',rows)
    assert sha(D/'cold.pt')==h
    print('Direct control check completed')
if __name__=='__main__':check()
