"""Check for a common displacement between pupil and illumination origin.

Motivated by opposing arcs in a first scan. Each ring is checked using the other's
preferred translation. This exploratory score is independent of the object fits.
"""
from circles import *
from scipy.ndimage import gaussian_filter,map_coordinates
def pool(images,d,scale,kind):
    x=images-images.mean(0)
    w=1. if kind=='full' else 1.65
    x=gaussian_filter(x,(0,.45*scale,.45*scale))
    u=np.arange(-5,5.01,.5)
    radii=np.arange(23,29.1,.5)
    y,xv=np.meshgrid(u,u,indexing='ij')
    theta=np.arctan2(d[1],d[0])
    center=x.shape[1]//2
    a=np.linspace(-.48*np.pi,.48*np.pi,121)
    vals=[]
    for i,t in enumerate(theta):
        def sample(dist):
            rad=radii[:,None,None]+dist
            px=(d[0,i]+xv.ravel()[None,:,None]+rad*np.cos(t+a))*scale+center
            py=(d[1,i]+y.ravel()[None,:,None]+rad*np.sin(t+a))*scale+center
            return map_coordinates(x[i],[py,px],order=1).mean(axis=-1)
        vals.append((sample(-w)-sample(w)).reshape(len(radii),len(u),len(u)))
    return np.stack(vals),radii,u
def compute(path):
    folder=J/'inputs'/'fold0'
    m=json.loads((folder/'meta.json').read_text());names=m['fit']+m['withhold']
    d=np.load(folder/'kxy.npy')*224
    o=np.load(folder/'observed.npy',mmap_mode='r')
    dark=np.mean([np.load(path/f'darkG-{j:02}.npy') for j in [0,1,2]],axis=0)
    out={}
    for ring,count in [(1,8),(2,12)]:
        files=[f'imG-{ring:02}-{i:02}.npy' for i in range(count)]
        ids=[names.index(f) for f in files]
        spectra=np.stack([spectrum(raw(np.load(path/name)-dark),1232) for name in files])
        for mode,images,size in [('full',spectra,1232),('crop',np.stack([spectrum(o[i].astype(float),896) for i in ids]),896)]:
            val,radii,u=pool(images,d[:,ids],size/224.,mode)
            out[f'{mode}_{ring}']=val
            print(mode,ring,flush=True)
    np.savez_compressed(ROOT/'tables'/'shifts.npz',**out,radii=radii,u=u)
def summary():
    d=np.load(ROOT/'tables'/'shifts.npz');r=d['radii'];u=d['u']
    i=np.flatnonzero(u==0)[0]
    rows=[];checks=[]
    for mode in ('full','crop'):
        for target in [25.5,26.5,'profile']:
            for ring in (1,2):
                v=d[f'{mode}_{ring}']
                def pick(y):
                    if target=='profile':return np.unravel_index(y.argmax(),y.shape)
                    j=np.argmin(abs(r-target))
                    return j,*np.unravel_index(y[j].argmax(),y[j].shape)
                j,y,x=pick(v.mean(0))
                store=dict(mode=mode,ring=ring,fixed=target,r=r[j],dx=u[x],dy=u[y],fit=v[:,j,y,x].mean(),zero=v[:,j,i,i].mean())
                for mm in ('full','crop'):
                    for rr in (1,2):
                        test=d[f'{mm}_{rr}']
                        base=test[:,j,i,i]
                        cmp=test[:,j,y,x]
                        checks.append(dict(**store,test_mode=mm,test_ring=rr,n=len(test),higher=int(sum(cmp>base)),
                            test_base=base.mean(),test_shifted=cmp.mean()))
                rows.append(store)
    res=pd.DataFrame(rows);res.to_csv(ROOT/'tables'/'best_shifts.csv',index=False)
    chk=pd.DataFrame(checks);chk.to_csv(ROOT/'tables'/'transfer.csv',index=False)
    print(res.round(4).to_string(index=False))
    print(chk[(chk['mode']=='full')&(chk.fixed==25.5)].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_folder',type=Path);args=p.parse_args()
    compute(args.raw_folder)
    summary()
