"""Verify prior bright-field survey using raw files and no dark-field frames."""
from arcs import *
def interpolate(src,fn,dark):
    c=np.load(src/'captures'/fn).astype(float)-dark
    mask=np.indices(c.shape).sum(axis=0)%2==0
    c[mask]=sum(np.roll(c,t,axis=d) for t in (-1,1) for d in (0,1))[mask]/4
    return c
def run(src):
    dark=np.mean([np.load(src/'captures'/f'darkG-0{j}.npy') for j in (0,1,2)],axis=0)
    rr=pd.read_csv(T/'captures.csv')
    records=[]
    for j,n in [(1,8),(2,12)]:
        tr=rr[rr.ring==j].reset_index(drop=True)
        assert len(tr)==n
        stack=np.stack([interpolate(src,fn,dark) for fn in tr.filename])
        d=tr[['kx','ky']].values.T
        ids=np.arange(n)%4!=0 # split 0 retained angles
        if (A/'inputs/fold0/meta.json').exists():
            assert set(tr[ids].filename)==set(fn for fn in json.loads((A/'inputs/fold0/meta.json').read_text())['fit'] if int(fn[4:6])==j)
        for y in range(168,1065,224):
            for x in range(168,1065,224):
                if abs(x-512)<224 and abs(y-360)<224:continue
                sl=stack[ids,y-112:y+112,x-112:x+112]
                records.append(dict(ring=j,x=x,y=y,**scan(sl,d[:,ids])))
        print('direct source in crop',j,scan(stack[:,248:472,400:624],d))
    a=pd.DataFrame(records);assert len(a)==42
    a.to_csv(T/'bf_survey.csv',index=False)
    p=a[['x','y']].values-616
    v=a[['dx','dy']].values
    s=np.sum((v-v.mean(0))*(p-p.mean(0)))/np.sum((p-p.mean(0))**2)
    offset=np.mean(v-s*p,axis=0)
    ref=json.loads((T/'bf_prediction.json').read_text())
    print('slope and translation',s,offset)
    np.testing.assert_allclose(s,ref['s'])
    np.testing.assert_allclose(offset,ref['center'])
if __name__=='__main__':run(Path(sys.argv[1]))
