"""Experiment 1. Physical-amplitude gradients at the saved amplitude-only solution."""
import sys,csv,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import numpy as np
import torch
from run import HERE,RINGS,load_data,setup,project,mse
from target import build,G,WHITE,BLACK,WHITE_PATCH
STEPS=(50,200,1000)
R=RINGS[:97]
TRAIN=len(R)
RING=list(map(int,np.unique(R)))
a0,p0,chart=build()
u=np.arange(-14,32)
y,x=np.indices(a0.shape)
plain=np.zeros_like(x,dtype=bool)
coords=[]
for box in chart['squares']:
    if box['kind']!='plain': continue
    cy,cx=box['cy'],box['cx']
    plain|=(np.maximum(abs(y-cy),abs(x-cx))<=35)
    for c,s in [(1,0),(0,1),(-1,0),(0,-1)]:
        v=np.arange(-22,23)[None,:]
        d=u[:,None]+36
        coords.append((cy+s*d+c*v,cx+c*d-s*v))
Y,X=np.moveaxis(np.array(coords),1,0)
assert Y.shape==(12,46,45)
assert np.all(a0[Y[:,u<0],X[:,u<0]]==BLACK) and np.all(a0[Y[:,u>=0],X[:,u>=0]]==WHITE)
assert np.all(a0[plain]==BLACK) and plain.sum()==3*71**2
dark=a0==BLACK
truth=torch.from_numpy(a0)
phase=torch.exp(1j*torch.from_numpy(p0))
def csvout(name,rows):
    with (ROOT/'tables'/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def getedge(arr):
    return arr[Y,X].astype(float)
def halo(amp):
    # Peak of line-averaged intensity for each original edge, fixed for all interventions.
    idx=np.where((u>=0)&(u<14))[0]
    j=idx[(getedge(amp)**2).mean(-1)[:,idx].argmax(1)]
    return j
def grad_run(state):
    data=load_data(HERE/'measurement.npz')
    model,opt=setup(data,'A')
    yobs=data['observed'][:TRAIN]
    fw=model.forward_model
    pu=data['pupil'][None]
    b=data['offsets'][:TRAIN,None,None]
    g=data['gains'][:TRAIN,None,None]
    def loss(a,sl=slice(None)):
        z=(a*phase)[None]
        raw=fw.capture_intensity(fw.windowed_spectra(z,sl)*pu[:,None])[0]
        p=raw*g[sl]+b[sl]
        return (torch.sqrt(p+.01)-torch.sqrt(yobs[sl]+.01)).square().sum()/yobs.numel()
    def grad(a,sl=slice(None)):
        v=a.detach().clone().requires_grad_()
        ell=loss(v,sl)
        return float(ell.detach()),torch.autograd.grad(ell,v)[0].detach().numpy()
    gradients=[];profiles=[];edge_rows=[];measures=[];valid=[];updates=[]
    for step in STEPS:
        ck=torch.load(state/f'{step:04d}.pt',map_location='cpu',weights_only=True)
        assert ck['arm']=='A' and ck['step']==step
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        with torch.no_grad():
            fitted=torch.sigmoid(model.object.raw_amplitude[0]).clone()
            assert torch.equal(model.object.phase[0],torch.from_numpy(p0))
            assert torch.equal(model.pupil(),pu)
            assert torch.allclose(model.backgrounds.incoherent_intensity(),b[:,0,0],rtol=1e-6,atol=1e-9)
            assert torch.equal(model.illumination_gains(),g[:,0,0])
            full=model.object()[0]
            snap=np.load(HERE/'fits'/'A'/f'{step:04d}.npz')
            assert np.array_equal(full.numpy(),snap['object'])
            assert torch.equal(fitted*phase,full)
        a=fitted.numpy()
        h=halo(a)
        peak=np.arange(12),h
        js=np.arange(12)[:,None],h[:,None]+np.array([-1,0,1])[None,:]
        # Positive template for the physical excess over true white in the exterior strip.
        ex=np.maximum(getedge(a)-WHITE,0)*((u>=0)&(u<14))[None,:,None]
        w=ex/ex.sum(axis=(1,2),keepdims=True)
        # Use the same evaluation rows for every counterfactual and ring.
        cases={'A':fitted,
               'B':torch.where(torch.from_numpy(dark),truth,fitted),
               'C':torch.where(torch.from_numpy(dark),fitted,truth),
               'D':truth,
               'B_local':torch.where(torch.from_numpy(plain),truth,fitted),
               'C_local':torch.where(torch.from_numpy(plain),fitted,truth)}
        for tag,amp in cases.items():
            all_loss,full_grad=grad(amp)
            if tag=='A':
                assert abs(all_loss/float(snap['train'])-1)<1e-5
                rawA=full_grad.copy()
            if tag=='D':assert all_loss<1.e-15
            grad_sum=np.zeros_like(full_grad,dtype=float);loss_sum=0.
            for r in RING+[-1]:
                if r==-1:
                    label='all';n=TRAIN;ell,val=all_loss,full_grad
                else:
                    ii=np.flatnonzero(R==r)
                    sl=slice(int(ii[0]),int(ii[-1])+1)
                    assert np.array_equal(np.arange(TRAIN)[sl],ii)
                    label=str(r);n=len(ii);ell,val=grad(amp,sl)
                    grad_sum+=val;loss_sum+=ell
                key=dict(step=step,case=tag,ring=label,leds=n)
                ge=getedge(val);line=ge.mean(-1)
                iline=(getedge(amp.numpy())**2).mean(-1)/WHITE**2
                peakg=line[peak]
                wide=line[js].mean(axis=1)
                eg=(ge*w).sum(axis=(1,2))
                for i in range(12):
                    edge_rows.append(dict(**key,edge=i,square=i//4,face=i%4,peak_row=u[h[i]],
                        peak_gradient=peakg[i],three_row_gradient=wide[i],excess_gradient=eg[i]))
                for delta,gg,intensity in zip(u,line.mean(0),iline.mean(0),strict=True):
                    profiles.append(dict(**key,delta=delta,relative_intensity=intensity,gradient=gg,descent=-gg))
                measures.append(dict(**key,loss=ell,peak_gradient=peakg.mean(),three_row_gradient=wide.mean(),
                    excess_gradient=eg.mean(),peak_brighten_count=(peakg<0).sum(),excess_brighten_count=(eg<0).sum()))
            err=np.linalg.norm(grad_sum-full_grad)/max(np.linalg.norm(full_grad),1e-25)
            assert err<2e-5 and abs(loss_sum-all_loss)<max(1e-15,all_loss*2e-6),(err,all_loss)
            valid.append(dict(step=step,case=tag,loss=all_loss,ring_loss_sum=loss_sum,ring_grad_relerr=err,
                              grad_norm=np.linalg.norm(full_grad),grad_max=abs(full_grad).max()))
            print(step,tag,'loss %.5g'%all_loss,'descent x 1e9',np.round(-1e9*np.array([peakg.mean(),wide.mean(),eg.mean()]),6),
                  'brighten',int((peakg<0).sum()),int((eg<0).sum()),flush=True)
        # Replay the optimizer's next update from the saved state, for comparison with the physical gradient.
        opt.zero_grad(set_to_none=True)
        base=mse(model(slice(None)),yobs[None])
        base.backward()
        chain=rawA*a*(1-a)
        diff=np.linalg.norm(model.object.raw_amplitude.grad[0].numpy()-chain)/np.linalg.norm(chain)
        assert diff<1.e-4,diff
        opt.step()
        with torch.no_grad():
            new=torch.sigmoid(model.object.raw_amplitude[0]).numpy()
            nextloss=float(mse(model(slice(None)),yobs[None]))
        if step<1000:
            expected=np.loadtxt(HERE/'fits'/'A'/'objective.csv',delimiter=',',skiprows=1)[step+1,1]
            assert abs(nextloss/expected-1)<1.e-6
        oldedge=getedge(a)
        newedge=getedge(new)
        delta=newedge-oldedge
        for i in range(12):
            updates.append(dict(step=step,edge=i,peak_row=u[h[i]],gradient=getedge(rawA)[i,h[i]].mean(),
                actual_da=delta[i,h[i]].mean(),excess_da=(delta[i]*w[i]).sum(),
                intensity_change=((newedge[i,h[i]]**2-oldedge[i,h[i]]**2)/WHITE**2).mean(),
                chain_relative_error=diff,next_training_loss=nextloss))
        print('Adam amplitude change at old peak',delta[peak].mean(),'chain error',diff,flush=True)
    for name,rows in dict(summary=measures,profiles=profiles,edges=edge_rows,validation=valid,adam=updates).items():csvout(name,rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--state',type=Path,default=HERE/'states'/'A')
    args=ap.parse_args()
    grad_run(args.state)
