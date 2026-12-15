"""Estimate an isotropic quadratic phase model on patches disjoint from the target crop.
Uses only illuminated frames within July specified fold's training split.
"""
from survey import *
def fit(a):
    center=a[['x','y']].to_numpy()-616
    observed=a[['dx','dy']].to_numpy()
    s=((observed-observed.mean(0))*(center-center.mean(0))).sum()/((center-center.mean(0))**2).sum()
    b=(observed-s*center).mean(0)
    target=b+s*(np.array([512,360])-616)
    rms=np.sqrt(np.mean((observed-(b+center*s))**2))
    return dict(s=s,center=b.tolist(),target=target.tolist(),rms=rms,quadratic=s*224)
def train(path,k=0):
    suffix='' if k==0 else f'_fold{k}'
    folder=J/'inputs'/f'fold{k}'
    m=json.loads((folder/'meta.json').read_text())
    xy=np.load(folder/'kxy.npy')*224
    dark=np.mean([np.load(path/f'darkG-{j:02}.npy') for j in [0,1,2]],axis=0)
    rows=[]
    for r in [1,2]:
        ids=[i for i,name in enumerate(m['fit']) if int(name[4:6])==r]
        assert len(ids)==(6 if r==1 else 9)
        stack=np.stack([raw(np.load(path/m['fit'][i])-dark) for i in ids])
        d=xy[:,ids]
        for y in range(168,1065,224):
            for x in range(168,1065,224):
                if abs(y-360)<224 and abs(x-512)<224:continue
                v=stack[:,y-112:y+112,x-112:x+112]
                result,_=scan(v,d)
                rows.append(dict(ring=r,x=x,y=y,**result))
    a=pd.DataFrame(rows)
    a.to_csv(ROOT/'tables'/f'fitonly{suffix}.csv',index=False)
    assert len(a)==42
    params=fit(a)
    (ROOT/'tables'/f'phase{suffix}.json').write_text(json.dumps(params,indent=2))
    print(params,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_folder',type=Path)
    p.add_argument('--fold',type=int,default=0)
    args=p.parse_args()
    train(args.raw_folder,args.fold)
