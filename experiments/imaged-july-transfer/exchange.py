"""Retain the late field, replace specified Fourier components by their early values."""
from spectrum import *
from scipy.spatial import cKDTree
v=np.rint(np.fft.fftfreq(N)*N)
rho=np.hypot(v[:,None],v)
def union(k,n,ids):
    dist=cKDTree(-np.load(I/f'kxy{k}.npy').T[ids]*224).query(np.stack([kx[inside],ky[inside]],axis=1))[0]
    mask=np.zeros((N,N),bool)
    mask[ij]=dist<=opt.loc[k,n]['Pupil radius']
    return mask
def sections(k):
    bf=union(k,1000,slice(None,16))
    allp=union(k,1000,slice(None))
    assert np.max(rho[bf])<44
    assert allp[(rho>=44)&(rho<48)].all()
    yield 'BF',bf
    yield 'DFonly',(allp&~bf)
    yield 'outside',~allp
    yield 'soft46',.5+.5*np.cos(np.minimum(abs(rho-46),4)*np.pi/4)
    yield 'wide',(rho>=40)&(rho<60)
    yield 'inner',(rho>=38)&(rho<42)
    yield 'outer',(rho>=42)&(rho<46)
    for low in range(0,100,4):
        yield f'{low:02d}',(rho>=low)&(rho<low+4)
def measure_image(z,info):
    w=np.mean(abs(z[W])**2)
    for name,(a,b,y) in zip(subjects,edges):
        curve=(abs(z[y:y+36,a:b])**2).mean(1)
        q=curve[:14].argmax()
        j=q+1+curve[q+1:25].argmin()
        yield dict(**info,feature=name,white=w,peak=curve[q]/w-1,dip=1-curve[j]/w,contrast=(curve[q]-curve[j])/w,
                fixed=curve[4:7].mean()/w-1,unscaled=curve[q]-1,local=curve[q]/curve[-10:].mean()-1,gap=j-q)
def swap():
    rows=[]
    for k in range(4):
        early,late=obj(k,200),obj(k,1000)
        for n,z in [(200,early),(1000,late)]:
            rows.extend(measure_image(z,dict(fold=k,band=str(n),operation='baseline')))
        U,V=fft2(early),fft2(late)
        for band,m in sections(k):
            for op in (['both','magnitude','phase','global','mid'] if band in ['40','44','48','soft46','wide','DFonly','outer'] else ['both']):
                if op=='both':delta=U-V
                if op=='magnitude':delta=(abs(U)-abs(V))*np.exp(1j*np.angle(V))
                if op=='phase':delta=abs(V)*np.exp(1j*np.angle(U))-V
                if op=='global':delta=U*np.exp(1j*np.angle(np.vdot(early,late)))-V
                if op=='mid':delta=.5*(U-V)
                target=late+ifft2(m*delta)
                rows.extend(measure_image(target,dict(fold=k,band=band,operation=op)))
        print('done',k,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(T/'swaps.csv',index=False)
    print(df.groupby(['band','operation'])[['peak','dip','contrast','fixed','local','unscaled','white']].mean().round(3).to_string())
if __name__=='__main__':swap()
