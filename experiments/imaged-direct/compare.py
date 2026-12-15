"""Freeze the two independent models and run the chart tests plus controls."""
import hashlib, csv, sys, json
from pathlib import Path
import numpy as np
import torch
from render import render
from diversity import generate,FAMILIES
import direct
D=Path(__file__).resolve().parent
P=D.parent
L=P/'imaged-inverse-large'
DEMO=P/'imaged-inverse-demo'
J=P/'imaged-july-whole'
S=P/'imaged-synthetic'
sys.path.insert(0,str(DEMO))
import reconstruct
from score_chart import score

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def table(name,rows):
    with (D/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def infer(y):
    v=y.clamp_min(0)[None]
    # Separate calls on the same measurements. No estimates shared.
    return {'cnn':cnn(v)[0], 'transformer':transformer.predict(v)[0]}

def run_charts():
    y=torch.from_numpy(np.load(DEMO/'views.npy'))
    truth=torch.from_numpy(np.load(DEMO/'target.npy'))
    phase=torch.exp(1j*torch.from_numpy(np.load(S/'truth.npz')['phase']))
    delta=float((render(truth,phase)-y).abs().max())
    print('Chart re-render maximum difference',delta)
    assert delta<1.e-5
    pred=infer(y)
    assert np.max(abs(pred['cnn'].numpy()-np.load(L/'large10.npy')))<2e-5
    for k,z in pred.items(): np.save(D/f'syn_{k}.npy',z.numpy())
    syn={'truth':truth,'original':torch.from_numpy(abs(np.load(S/'fits/A/1000.npz')['object'])), **pred}
    rows=[]
    for k,z in syn.items():
        err=(z-truth).square()
        m=dict(method=k,**score(z.numpy()),interior=float(err[24:-24,24:-24].mean().sqrt()))
        rows.append(m)
        print(m)
    table('synthetic',rows)
    stack=torch.from_numpy(np.load(J/'observations.npy'))
    assert stack.shape==(97,360,360)
    print('July negative proportion',float((stack<0).float().mean()))
    july=infer(stack)
    assert np.max(abs(july['cnn'].numpy()-np.load(J/'network.npy')))<2.e-5
    for k,z in july.items():
        assert z.shape==(1440,1440) and z.isfinite().all()
        np.save(D/f'july_{k}.npy',z.numpy())
    print('Both CNN predictions match archived results')
    # Remove one bar, re-render every input, then reconstruct again.
    deleted=[]
    for b in json.loads((DEMO/'chart.json').read_text())['bars']:
        if (b['group'],b['element'])!=(9,3):continue
        u,v=torch.meshgrid(torch.arange(576)-b['cx'],torch.arange(576)-b['cy'],indexing='xy')
        if b['axis']=='Y':u,v=v,u
        p=b['pitch']
        erase=(u.abs()<p/4)&(v.abs()<1.25*p)
        mid=(u.abs()<=p/8)&(v.abs()<=.6*p)
        a=truth.clone()
        assert a[erase].max()<1.e-4
        a[erase]=.55
        after=infer(render(a,phase))
        for k,z in after.items():
            np.save(D/f'del_{b["axis"]}_{k}.npy',z.numpy())
            deleted.append(dict(axis=b['axis'],method=k,before=float((pred[k][mid]/.55).square().mean()),
                                after=float((z[mid]/.55).square().mean())))
    table('deletion',deleted)
    print(deleted)
    # Move both amplitude and phase by known subpixel offsets before rendering.
    rows=[]
    for dy in range(4):
        for dx in range(4):
            a=torch.roll(truth,(dy,dx),(0,1))
            ph=torch.roll(phase,(dy,dx),(0,1))
            for k,z in infer(render(a,ph)).items():
                aligned=torch.roll(z,(-dy,-dx),(0,1))
                rows.append(dict(method=k,dy=dy,dx=dx,**score(aligned.numpy())))
    table('placements',rows)
    # Integer translation of all 97 measurements, undo on output. No averaging.
    rows=[]
    for dy in range(8):
        for dx in range(8):
            for k,z in infer(torch.roll(y,(dy,dx),(1,2))).items():
                aligned=torch.roll(z,(-4*dy,-4*dx),(0,1))
                e=(aligned-pred[k])[64:-64,64:-64]
                rows.append(dict(method=k,dy=dy,dx=dx,**score(aligned.numpy()),
                                 interior_change=float(e.square().mean().sqrt())))
    table('grid',rows)

def other():
    scenes=[]
    prior={int(x['index']):x for x in csv.DictReader((L/'independent_scenes.csv').open()) if x['method']=='large10'}
    for i in range(30000,30064):
        a,p=generate(i)
        assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()==prior[i]['sha256']
        truth=torch.from_numpy(a)
        y=render(truth,torch.exp(1j*torch.from_numpy(p)))
        for k,z in infer(y).items():
            e=(z-truth).square()
            rmse=float(e.mean().sqrt())
            if k=='cnn':assert abs(rmse-float(prior[i]['rmse']))<1.e-5
            scenes.append(dict(scene=i,family=FAMILIES[i%8],method=k,rmse=rmse,interior=float(e[24:-24,24:-24].mean().sqrt())))
    table('independent',scenes)

if __name__=='__main__':
    torch.set_num_threads(2)
    assert (L/'large_long_counts.csv').read_bytes()==(D/'direct_counts.csv').read_bytes()
    assert (L/'manifest.csv').read_bytes()==(D/'manifest.csv').read_bytes()
    paths={'cnn':DEMO/'large_long_10000.pt','transformer':D/'direct_10000.pt'}
    h={k:sha(p) for k,p in paths.items()}
    assert h['cnn']=='02c6c6b4af0d0904d9bdebc303b01b19e1d21d420456f2d1b02d4996d33db460'
    cnn=reconstruct.load_model().requires_grad_(False)
    transformer=direct.load_model().requires_grad_(False)
    for b in ['mu','scale','center_bg']:
        d=float((getattr(cnn,b)-getattr(transformer,b)).abs().max())
        print('Normalization delta',b,d)
        assert d<1e-6
    info={'sha256':h,'parameter_counts':{k:sum(p.numel() for p in net.parameters()) for k,net in [('cnn',cnn),('transformer',transformer)]}}
    print(info)
    with torch.inference_mode():
        run_charts()
        other()
    for k,m in [('cnn',cnn),('transformer',transformer)]:
        checkpoint=torch.load(paths[k],map_location='cpu',weights_only=True)
        assert sha(paths[k])==h[k] and all(torch.equal(checkpoint[key],v) for key,v in m.state_dict().items())
    (D/'frozen.json').write_text(json.dumps(info,indent=2)+'\n')
    print('All frozen checks passed')
