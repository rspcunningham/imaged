"""Direct inverse generalization and remeasurement in the known synthetic optics."""
from model import *
from learn import load_net,invert,fetch,ntrain,ntest
import sys
def rmse(a,b):return float((a-b).square().mean().sqrt())
def stats(name,x):
    p=measure(x)
    tr,te=loss(p)
    return dict(name=name,**scores(x),train=float(tr),test=float(te),raw_rms=rmse(y,p))
@torch.no_grad()
def assess(final):
    net=load_net()
    rows=[]
    for j in range(ntrain,ntrain+ntest):
        sig,x=fetch(j)
        pred=invert(net,sig)
        simple=(sig[:1].square()-.01-offset[0]).clamp_min(0).sqrt().repeat_interleave(4,1).repeat_interleave(4,2)[0]
        rows.append(dict(id=j,cnn=rmse(pred,x),center=rmse(simple,x)))
    write('scenes',rows)
    print('Generalization errors',np.mean([v['center'] for v in rows]),np.mean([v['cnn'] for v in rows]))
    base=invert(net,(y[:97]+.01).sqrt())
    np.save(D/'learned.npy',base.numpy())
    # Strip out only the known planted bright shoulders. Test whether the network reacts
    # to changed measurements with everything else identical.
    remove=truth>WHITE
    plain=truth.clone().clamp_max_(WHITE)
    blank=invert(net,(render(plain)+.01).sqrt())
    np.save(D/'no_shoulders.npy',blank.numpy())
    actual=truth.square()-plain.square()
    result=base.square()-blank.square()
    signal=(actual*result).sum()/actual.square().sum()
    extra=dict(shoulder_response=float(signal),peak_18_percent_true=float(scores(truth)['planted']),
               rmse_within_shoulders=rmse(base[remove],truth[remove]),rmse_if_missing=rmse(plain[remove],truth[remove]))
    for k in [16,4]:
        other=torch.from_numpy(np.load(D/f'period{k}.npy'))
        est=invert(net,(render(other)+.01).sqrt())
        extra[f'p{k}_response']=float(((other-truth)*(est-base)).sum()/(other-truth).square().sum())
        extra[f'p{k}_change_ratio']=float((est-base).norm()/(other-truth).norm())
    print(extra,flush=True)
    (D/'control.json').write_text(json.dumps(extra,indent=2))
    fields={'truth':truth,'cnn':base}
    for n in [0,200,1000]:
        fields[f'original_{n}']=torch.from_numpy(abs(np.load(HERE/'fits/A'/f'{n:04}.npz')['object']))
    for k in ['native_dg','smooth_dg','smooth_da','native_da']:
        fields[k+'_1000']=torch.from_numpy(np.load(HERE/'experiment2/fits'/k/'1000.npy'))
    if final:
        for k in ['sa','dg']:
            for n in [10,50,200,500,1000]:
                fields[f'cnn_{k}_{n}']=torch.from_numpy(np.load(D/f'{k}_{n}.npy'))
    items=[]
    for key,a in fields.items():
        d=stats(key,a)
        print(key,*(round(d[i],5) for i in ['field_rmse','halo','planted','bar_intensity_rmse']),d['train'],d['test'],flush=True)
        items.append(d)
    write('evaluation',items)
if __name__=='__main__':assess('--final' in sys.argv)
