"""Translate expected BF arcs on a grid. Compare known forward-model simulations."""
from circles import *
def scan(a,d,w=1.65,rr=25.5):
    b=448;scale=2
    z=np.stack([spectrum(v.astype(float),b) for v in a])
    z=gaussian_filter(z-z.mean(axis=0),(0,.45*scale,.45*scale))
    # Vectorized open semicircle templates. Threshold values avoid relying on sign of frequency.
    u=np.arange(-12,13,dtype=float)
    dy,dx=np.meshgrid(u,u,indexing='ij')
    z0=z.shape[1]//2
    theta=np.arctan2(d[1],d[0])
    a=np.linspace(-np.pi*.48,np.pi*.48,65)
    curves=[]
    for j,t in enumerate(theta):
        def delta(r):
            px=(d[0,j]+dx.ravel()[:,None]+r*np.cos(a+t))*scale+z0
            py=(d[1,j]+dy.ravel()[:,None]+r*np.sin(a+t))*scale+z0
            return map_coordinates(z[j],[py,px],order=1).mean(-1)
        curves.append((delta(rr-w)-delta(rr+w)).reshape(len(u),len(u)))
    v=np.mean(curves,axis=0)
    y,x=np.unravel_index(np.argmax(v),v.shape)
    return dict(dx=u[x],dy=u[y],peak=v[y,x],at_zero=v[len(u)//2,len(u)//2],limit=bool(abs(u[x])==12 or abs(u[y])==12)),v
def survey(path,cache):
    data=np.load(cache/'control.npz')
    dark=np.mean([np.load(path/f'darkG-{j:02}.npy') for j in [0,1,2]],axis=0)
    rows=[];mocks=[];maps={}
    for ring,sl in [(1,slice(0,8)),(2,slice(8,20))]:
        d=data['d'][:,sl]
        stack=np.stack([raw(np.load(path/f'imG-{ring:02}-{i:02}.npy')-dark) for i in range(d.shape[1])])
        for name in data.files:
            if name=='d':continue
            n,x,y=map(int,name.split('_'))
            fit,v=scan(data[name][sl],d)
            mocks.append(dict(ring=ring,step=n,shift_x=x,shift_y=y,**fit))
            if x==0 and n==1000:maps[f'control_{ring}']=v
        for x,y in [(x,y) for y in range(168,1065,224) for x in range(168,1065,224)]+[(512,360)]:
            sel=stack[:,y-112:y+112,x-112:x+112]
            results,v=scan(sel,d)
            if (x,y)==(512,360):maps[f'real_{ring}']=v
            rows.append(dict(ring=ring,x=x,y=y,**results))
    np.savez(ROOT/'tables'/'survey_maps.npz',**maps)
    sims=pd.DataFrame(mocks);sims.to_csv(ROOT/'tables'/'simulation.csv',index=False)
    a=pd.DataFrame(rows);a.to_csv(ROOT/'tables'/'survey.csv',index=False)
    print(sims.round(3).to_string(index=False))
    for (k,v) in a.groupby('ring'):
        print(k,'target',v.iloc[-1].to_dict())
        for q in ['dx','dy']:print(v.iloc[:-1].pivot(index='y',columns='x',values=q))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw_folder',type=Path)
    p.add_argument('--cache',type=Path,default=ROOT/'cache')
    a=p.parse_args();survey(a.raw_folder,a.cache)
