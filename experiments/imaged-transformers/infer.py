from net import *
import csv,time,os
from score_chart import score
torch.set_num_threads(int(os.getenv('TEST_THREADS','3')))
J=P/'imaged-july-whole'
META=json.loads((DEMO/'chart.json').read_text())
def load(mode):
    ck=torch.load(D/(mode+'.pt'),map_location='cpu',weights_only=True)
    assert ck['mode']==mode and ck['updates']==3072 and ck['bs']==4
    m=Corrector()
    m.load_state_dict(ck['model'],strict=True)
    return m.eval().to(memory_format=torch.channels_last).requires_grad_(False)
def hashes():
    return {k:sha(f) for k,f in [('iter',D/'iter.pt'),('cold',D/'cold.pt'),('cnn',DEMO/'large_long_10000.pt')]}
def write(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def error(y0,y1):
    return float(((y0+.01).clamp_min(0).sqrt()-(y1+.01).clamp_min(0).sqrt()).square().mean())
def region(b):
    x,y=b['cx'],b['cy']
    p=b['pitch']
    u,v=np.meshgrid(np.arange(576)-x,np.arange(576)-y)
    if b['axis']=='Y':u,v=v,u
    return (abs(u)<p/4)&(abs(v)<1.25*p),(abs(u)<=p/8)&(abs(v)<=.6*p)
@torch.no_grad()
def recon(key,physics,y,nets,verbose=False):
    c=back(y[None].clamp_min(0))[0]
    out={'cnn':c}
    if key:np.save(D/f'{key}_cnn.npy',c.numpy())
    for mode,model in nets.items():
        t=time.monotonic()
        traj=sample(model,mode,physics,y,c,progress=verbose)
        out[mode]=traj[-1]
        if key:
            print('sample',key,mode,round(time.monotonic()-t,2),flush=True)
            for i,a in enumerate(traj,1):
                np.save(D/f'{key}_{mode}_{i}.npy',a.numpy())
    return out
@torch.no_grad()
def synthetic(nets):
    ph=Physics(144)
    y=torch.from_numpy(np.load(DEMO/'views.npy'))
    assert y.shape==(97,144,144)
    assert np.array_equal(y.numpy(),np.load(P/'imaged-synthetic/measurement.npz')['observed'][:97])
    out=recon('syn',ph,y,nets,True)
    truth=torch.from_numpy(np.load(DEMO/'target.npy'))
    assert np.max(abs(out['cnn'].numpy()-np.load(L/'large10.npy')))<2e-5
    actual=torch.exp(1j*torch.from_numpy(np.load(P/'imaged-synthetic/truth.npz')['phase']))
    assert (ph.render(truth*actual)-y).abs().max()<1.e-5
    yy=ph.render(truth*actual,held=True)
    metrics=[]
    for k,z in out.items():
        m=score(z.numpy())
        t=np.s_[24:-24,24:-24]
        metrics.append(dict(method=k,**m,interior_rmse=float((z[t]-truth[t]).square().mean().sqrt()),
             camera_flat=error(ph.render(z.to(torch.complex64),held=True),yy),camera_oraclephase=error(ph.render(z*actual,held=True),yy)))
        print(metrics[-1],flush=True)
    write('synthetic',metrics)
    for b in META['bars']:
        if b['group']!=9 or b['element']!=3:continue
        remove,centre=region(b)
        a=truth.clone()
        assert a[remove].max()<1e-4
        a[remove]=.55
        meas=ph.render(a*actual)
        rep=recon(None,ph,meas,nets)
        for row in metrics:
            k=row['method']
            np.save(D/f'del_{b["axis"]}_{k}.npy',rep[k].numpy())
            row['before_'+b['axis']]=float((out[k][centre]/.55).square().mean())
            row['after_'+b['axis']]=float((rep[k][centre]/.55).square().mean())
    write('synthetic',metrics)
@torch.no_grad()
def other(nets):
    ph=Physics(144)
    rows=[]
    for i in range(50000,50016):
        a,p=generate(i)
        truth=torch.from_numpy(a)
        y=ph.render(truth*torch.exp(1j*torch.from_numpy(p)))
        out=recon(None,ph,y,nets)
        for k,z in out.items():
            e=(z-truth).square()
            rows.append(dict(scene=i,family=FAMILIES[i%8],method=k,rmse=float(e.mean().sqrt()),interior=float(e[24:-24,24:-24].mean().sqrt())))
        print('Independent scene',i,[round(r['interior'],5) for r in rows[-3:]],flush=True)
        write('independent',rows)
@torch.no_grad()
def july(nets):
    assert json.loads((P/'imaged-july-comparison/inputs/fold0/meta.json').read_text())['fit']==split['fit']
    ph=Physics(360)
    y=torch.from_numpy(np.load(J/'observations.npy'))
    assert y.shape==(97,360,360)
    out=recon('july',ph,y,nets,True)
    assert np.max(abs(out['cnn'].numpy()-np.load(J/'network.npy')))<2e-5
    for k,z in out.items():
        q=ph.render(z.to(torch.complex64),held=True)-off[97:]
        np.save(D/f'predict_{k}.npy',q.numpy())
    print('July done')
if __name__=='__main__':
    start=time.monotonic()
    nets={k:load(k) for k in ('iter','cold')}
    h=hashes()
    (D/'frozen.json').write_text(json.dumps(h,indent=2))
    for test in (synthetic,other,july):
        print('Testing',test.__name__,round(time.monotonic()-start,1))
        test(nets)
        assert h==hashes()
        for k,m in nets.items():
            assert all(torch.equal(v,m.state_dict()[name]) for name,v in load(k).state_dict().items())
    print('Frozen checks passed',round(time.monotonic()-start,1))
