"""From initialization, hold all opaque pixels at their true amplitudes. Change nothing else."""
import time
from probe import ROOT,HERE,np,torch,csv,getedge,u,dark,truth,WHITE_PATCH,WHITE,mse,load_data,setup
from run import KEEP
def get_metrics(v):
    x0,y0,x1,y1=WHITE_PATCH
    w=(v[y0:y1,x0:x1].astype(float)**2).mean()
    prof=(getedge(v)**2).mean(2)
    peak=prof[:,(u>=0)&(u<=13)].max(axis=1)
    return dict(overshoot=peak.mean()/w-1,absolute_overshoot=peak.mean()/WHITE**2-1,
        white=w,undershoot=1-prof[:,(u>=12)&(u<=24)].min(axis=1).mean()/w,
        peak_at=u[(u>=0)&(u<=13)][prof[:,(u>=0)&(u<=13)].mean(axis=0).argmax()])
def main():
    data=load_data(HERE/'measurement.npz')
    model,opt=setup(data,'A')
    train=data['observed'][None,:97]
    mask=torch.from_numpy(dark)
    raw=model.object.raw_amplitude
    with torch.no_grad():
        initial=np.load(HERE/'fits'/'A'/'0000.npz')['object']
        assert np.array_equal(model.object()[0].numpy(),initial)
        raw[0,mask]=torch.logit(truth[mask])
        target=raw[0,mask].clone()
        assert np.array_equal(model.object()[0].numpy()[~dark],initial[~dark])
    out=ROOT/'clamped'
    out.mkdir(exist_ok=True)
    start=time.monotonic()
    with (ROOT/'tables'/'clamped.csv').open('w',buffering=1) as f,(ROOT/'tables'/'clamped_train.csv').open('w',buffering=1) as t:
        tr=csv.writer(t);tr.writerow(['step','loss'])
        for n in range(1001):
            opt.zero_grad(set_to_none=True)
            loss=mse(model(slice(None)),train)
            err=float(loss.detach())
            assert np.isfinite(err)
            tr.writerow([n,err])
            if n in KEEP:
                with torch.no_grad():
                    assert torch.equal(raw[0,mask],target)
                    amp=torch.sigmoid(raw[0]).numpy()
                    assert np.max(abs(amp[dark]-truth.numpy()[dark]))<1e-11
                    orig=np.load(HERE/'fits'/'A'/f'{n:04d}.npz')
                    row=dict(step=n,loss=err,**get_metrics(amp),base_loss=float(orig['train']),
                             **{'base_'+k:v for k,v in get_metrics(abs(orig['object'])).items()})
                    if n==0:
                        wr=csv.DictWriter(f,fieldnames=list(row))
                        wr.writeheader()
                    wr.writerow(row)
                    if n in [0,50,200,1000]:
                        np.save(out/f'{n:04d}.npy',amp)
                    if n%100==0 or n in [1,5,10,25,50]:
                        print(n,'overshoot %.4f baseline %.4f loss %.7g'%(row['overshoot'],row['base_overshoot'],err),
                              round(time.monotonic()-start,2),flush=True)
            if n==1000:break
            loss.backward()
            raw.grad[0].masked_fill_(mask,0.)
            opt.step()
if __name__=='__main__':main()
