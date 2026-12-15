from exchange import *
def change():
    rows=[];stats=[]
    for k in range(4):
        u,v=obj(k,200),obj(k,1000)
        U,V=fft2(u),fft2(v)
        for lo,hi in [(j,j+4) for j in range(0,100,4)]+[(40,60),(37,60)]:
            sel=(rho>=lo)&(rho<hi)
            a,b=U[sel],V[sel]
            t=np.vdot(a,b)
            scale=np.linalg.norm(b)/np.linalg.norm(a)
            stats.append(dict(fold=k,low=lo,high=hi,rms_ratio=scale,complex_coherence=abs(t)/(np.linalg.norm(a)*np.linalg.norm(b)),
                mean_phase=np.angle(t,deg=True),mae_phase=np.average(abs(np.angle(a.conj()*b,deg=True)),weights=abs(a*b)),
                fraction_delta_radial=1-np.linalg.norm(b-scale*a)**2/np.linalg.norm(b-a)**2))
            if lo in [40,44,48] or hi==60:
                z=v+ifft2(V*sel*(1/scale-1))
                rows.extend(measure_image(z,dict(fold=k,low=lo,high=hi,operation='scale',scale=1/scale)))
    d=pd.DataFrame(stats)
    d.to_csv(T/'late_vs_early.csv',index=False)
    s=pd.DataFrame(rows)
    s.to_csv(T/'scaled.csv',index=False)
    print(d.query('28<=low<=60').groupby(['low','high']).mean().round(3).to_string())
    print(s.groupby(['low','high']).mean(numeric_only=True).round(3).to_string())
def check():
    # Compare the pooled estimates on either side of the bright-field envelope and across neighboring thresholds.
    rows=[]
    xs=[('bf',variant('full')),('recon',variant('recon')),('no86',variant('no86')),('no9',variant('no9')),('no86or9',variant('no86or9'))]
    for k in range(4):
        for n in (200,1000):
            u=obj(k,n)-1
            data=[]
            for name,X in xs:
                mask=M.get(name,M['full'])
                Y=fourier(mask*u)
                data.append((name,X,Y))
            ideal=fourier(getref())*aperture(k,n)
            for tag,h in [('union',1),('stepHalf',np.where(r>=BF,.5,1)),('phase45',np.exp(1j*np.pi/4*(r>=BF)))]:
                data.append((tag,variant('full'),fourier(M['full']*ifourier(h*ideal))))
            for name,X,Y in data:
                for cut in list(range(30,57,2))+[BF]:
                    sel=(r>=cut-4)&(r<cut+4)
                    info=metrics(X[sel],Y[sel],(r[sel]>=cut).astype(int))
                    for i,side in enumerate(['below','above']):
                        rows.append(dict(fold=k,step=n,method=name,cut=cut,side=side,**{a:q[i] for a,q in info.items()}))
    df=pd.DataFrame(rows)
    df.to_csv(T/'boundary.csv',index=False)
    print('cut',BF,OUT)
    print(df[df.cut==BF].groupby(['method','step','side'])[['mod','rms','coherence','angle_mae','angle']].mean().round(3).to_string())
if __name__=='__main__':
    change()
    check()
