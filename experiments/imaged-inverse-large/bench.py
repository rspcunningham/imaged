"""Fixed synthetic chart and paired feature interventions, separate from training."""
from pathlib import Path
import hashlib, csv, json, time, sys
import numpy as np, torch
from model import truth,phase,y,render,measure,loss,scores,HERE,meta,G,WHITE
from measure import Y,X,PY,PX,u as axis
from learn import Inverse, invert
from diversity import generate,FAMILIES
D=Path(__file__).resolve().parent
P=D.parent/'imaged-inverse'
TEST=[b for b in meta['bars'] if b['group']==9]
FITS={'pilot':P/'inverse.pt','large2':D/'large_short_2000.pt','pilot10':D/'pilot_long_10000.pt','large10':D/'large_long_10000.pt'}
EXTRA={'subset2':D/'subset_short_2000.pt'}
def table(name,rows):
    path=D/f'{name}.csv'
    with path.with_suffix('.stage').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
    path.with_suffix('.stage').replace(path)
def load(name):
    net=Inverse()
    net.load_state_dict(torch.load((FITS | EXTRA)[name],weights_only=True,map_location='cpu'))
    return net.eval()
def mask(b):
    pitch=b['pitch'];x,y=b['cx'],b['cy']
    side=int(np.ceil(1.35*pitch))
    q=np.s_[y-side:y+side+1,x-side:x+side+1]
    u,v=np.meshgrid(np.arange(-side,side+1),np.arange(-side,side+1))
    if b['axis']=='Y':u,v=v,u
    return q,u,v
def without_bar(b):
    a=truth.clone()
    r,u,v=mask(b)
    t=(abs(u)<b['pitch']/4)&(abs(v)<b['pitch']*1.25)
    assert torch.all(a[r][t]<1e-4)
    a[r][t]=WHITE
    return a
def stripe(im,b):
    q,u,v=mask(b)
    pitch=b['pitch']
    values=im[q]
    p=abs(v)<=.6*pitch
    # Mean of the middle half of each bar or gap.
    m=[values[p & (abs(u-j*pitch)<=(pitch/8))].mean() for j in (-1,-.5,0,.5,1)]
    d1=m[1]-max(m[0],m[2]);d2=m[3]-max(m[2],m[4])
    return dict(left=m[0],gap1=m[1],middle=m[2],gap2=m[3],right=m[4],margin1=d1,margin2=d2,
                minimum=min(d1,d2),passes=int(d1>0)+int(d2>0),strong=int(d1>.20)+int(d2>.20))
def profiles(im,b):
    q,u,v=mask(b)
    for c in np.unique(u):
        yield dict(position=c,intensity=float(im[q][(u==c)&(abs(v)<=.6*b['pitch'])].mean()))
def chart_summary(name,a):
    im=(a.numpy().astype(float)/WHITE)**2
    ref=(truth.numpy().astype(float)/WHITE)**2
    m=scores(a)
    tr,he=loss(measure(a))
    m.update(camera_train=tr.item(),camera_reserved=he.item())
    bars=[]; lines=[]
    for item,b in enumerate(TEST):
        q,_,_=mask(b)
        tag=dict(method=name,feature='9.'+str(b['element']),axis=b['axis'])
        bars.append(dict(**tag,**stripe(im,b),rmse=np.mean((im[q]-ref[q])**2)**.5))
        lines.extend(dict(**tag,**v) for v in profiles(im,b))
    edges=[]
    for kind,yy,xx in [('plain',Y,X),('real',PY,PX)]:
        pp=im[yy,xx].mean(2)
        tt=ref[yy,xx].mean(2)
        region=(axis>=0)&(axis<14)
        m[kind+'_abs_peak']=pp[:,region].max(1).mean()-1
        m[kind+'_edge_rmse']=np.mean((pp[:,region]-tt[:,region])**2)**.5
        for i,profile in enumerate(pp):
            edges.extend(dict(method=name,edge=i,kind=kind,position=k,intensity=v) for k,v in zip(axis,profile))
    for key,sel in [('fine',bars),('finest',[v for v in bars if v['feature']=='9.3'])]:
        m[key+'_rmse']=np.mean([v['rmse'] for v in sel])
        for col in ['passes','strong']:m[key+'_'+col]=sum(v[col] for v in sel)
        m[key+'_margin']=min(v['minimum'] for v in sel)
    assert abs(m['fine_rmse']-m['bar_intensity_rmse'])<1e-5
    table('bars_'+name,bars);table('profiles_'+name,lines);table('edges_'+name,edges)
    table('score_'+name,[dict(method=name,**m)])
    print(name,'halo %.2f%% real %.2f%% rmse %.5f finest %.4f gap %d/4 min %+.3f'%(100*m['halo'],100*m['planted'],m['field_rmse'],m['finest_rmse'],m['finest_passes'],m['finest_margin']),flush=True)
def legacy(name):
    if name=='truth':return truth
    if name=='original':return torch.from_numpy(abs(np.load(HERE/'fits/A/1000.npz')['object']))
    if name=='smooth':return torch.from_numpy(np.load(HERE/'experiment2/fits/smooth_dg/1000.npy'))
    if name=='pilotgd':return torch.from_numpy(np.load(P/'dg_1000.npy'))
    return torch.from_numpy(np.load(D/f'{name}.npy'))
def auxiliary(name,net,x):
    z=(x.numpy().astype(float)/WHITE)**2
    rows=[]
    for b in TEST:
        change=without_bar(b)
        other=invert(net,(render(change)+.01).sqrt())
        r=(other.numpy().astype(float)/WHITE)**2
        s1=stripe(z,b);s2=stripe(r,b)
        rows.append(dict(method=name,feature='9.'+str(b['element']),axis=b['axis'],middle_present=s1['middle'],middle_absent=s2['middle'],response=s2['middle']-s1['middle'],
           adjacent_change=np.mean([abs(s2[k]-s1[k]) for k in ['left','gap1','gap2','right']])))
        if b['element']==3:np.save(D/f'{name}_removed_{b["axis"]}.npy',other.numpy())
    table('deleted_'+name,rows)
    noplain=truth.clamp_max(WHITE)
    other=invert(net,(render(noplain)+.01).sqrt())
    np.save(D/f'{name}_unrimmed.npy',other.numpy())
    delta=(truth.square()-noplain.square()).numpy()
    yp=(x.square()-other.square()).numpy()
    slope=(delta*yp).sum()/(delta**2).sum()
    plain=other.numpy()[PY,PX]**2/WHITE**2
    real=x.numpy()[PY,PX]**2/WHITE**2
    k=(axis>=0)&(axis<14)
    table('rimcheck_'+name,[dict(method=name,projection=slope,with_rim=real.mean(-1)[:,k].max(1).mean()-1,
        without_rim=plain.mean(-1)[:,k].max(1).mean()-1,change_at_true_peak=(real-plain)[:,axis==7].mean())])
@torch.no_grad()
def evaluate(name):
    if name in FITS or name in EXTRA:
        net=load(name); a=invert(net,(y[:97]+.01).sqrt())
        if name=='pilot':assert np.allclose(np.load(P/'learned.npy'),a.numpy(),atol=1e-5)
        np.save(D/f'{name}.npy',a.numpy())
        auxiliary(name,net,a)
    else:a=legacy(name)
    chart_summary(name,a)
@torch.no_grad()
def generalization():
    nets={n:load(n) for n in FITS}
    tab=[]
    for i in range(64):
        idx=i+30000
        a,p=generate(idx)
        key=hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()
        x=torch.from_numpy(a)
        s=(render(x,torch.exp(1j*torch.from_numpy(p)))+.01).sqrt()
        for name,net in nets.items():
            z=invert(net,s)
            tab.append(dict(index=idx,family=FAMILIES[i%8],sha256=key,method=name,rmse=float((z-x).square().mean().sqrt())))
        if i%16==15:print('test scenes',i+1,flush=True)
    table('independent_scenes',tab)
if __name__=='__main__':
    for n in sys.argv[1:]:
        if n=='test':generalization()
        else:evaluate(n)
