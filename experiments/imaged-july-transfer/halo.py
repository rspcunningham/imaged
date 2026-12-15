"""Exact frequency breakdown at real July rims, with and without using the chart."""
from spectrum import *
freq=np.rint(np.fft.fftfreq(N)*N)
rho=np.hypot(freq[:,None],freq)
# One bin per cycle. Clip the tail to the last bin.
index=np.minimum(100,np.floor(rho)).astype(np.int32).ravel()
def project(kernel,F):
    return np.bincount(index,(np.conj(fft2(kernel))*F).real.ravel())/N**2
def pointset(z0,z1,a,b,y):
    u,v=[(abs(z[y:y+25,a:b])**2).mean(1) for z in (z0,z1)]
    p,q=[int(t[:14].argmax()) for t in (u,v)]
    j=q+1+int(v[q+1:25].argmin())
    def patch(i,h=1):
        l=np.zeros((N,N))
        l[y+i:y+i+h,a:b]=1/(b-a)/h
        return l
    return dict(peak=patch(q),early=patch(p),peak_dip=patch(q)-patch(j),
                fixed=patch(4,3),fixed_dip=patch(4,3)-patch(14,3))
def decompose():
    rows=[]
    for k in range(4):
        u,v=obj(k,200),obj(k,1000)
        di=abs(v)**2-abs(u)**2
        fi=fft2(di);fz=fft2(v-u)
        for name,(a,b,y) in zip(subjects,edges):
            for metric,w in pointset(u,v,a,b,y).items():
                truth=(w*di).sum()
                for mode,s in [('intensity',project(w,fi)),('field',project(w*(u+v),fz))]:
                    assert abs(s.sum()-truth)<1.e-10
                    rows.append(pd.DataFrame(dict(fold=k,feature=name,mode=mode,metric=metric,low=np.arange(101),delta=s,total=truth)))
    df=pd.concat(rows)
    df.to_csv(T/'edge_bands.csv',index=False)
    df['band']=pd.cut(df.low,[0,20,32,36,40,44,48,52,60,68,82,100,101],right=False)
    g=df.groupby(['mode','metric','band','fold','feature'],observed=True).delta.sum().groupby(level=[0,1,2],observed=True).mean()
    print(g.unstack().round(3).to_string())
    print('totals',g.groupby(level=[0,1]).sum())
def predict():
    # Fit elsewhere on the target. Predict changes at the three original strips, fixed at their true coordinates.
    rows=[]
    sources=['full','noEdges','excludeOne','noEdges_recon','noEdges_vertical','noEdges_smooth']
    for k in range(4):
        u,v=obj(k,200),obj(k,1000)
        di=abs(v)**2-abs(u)**2
        slots=[pointset(u,v,*e) for e in edges]
        for source in sources:
            image=getref('recon' if source.endswith('recon') else 'bf')
            F=fourier(image)
            for j,(name,(a,b,y),weights) in enumerate(zip(subjects,edges,slots)):
                method=['noSquare','no81','no86'][j] if source=='excludeOne' else source.split('_')[0]
                m=M[method]
                if method!='full':assert not np.any(m[y:y+25,a:b])
                X=fourier(m*image)
                group=(r//(8 if source.endswith('smooth') else 4)).astype(int)
                keep=(abs(ky[inside])>=abs(kx[inside])) if source.endswith('vertical') else np.ones_like(group,dtype=bool)
                for sig,delta in [('intensity',di),('field',v-u)]:
                    Y=fourier(m*delta)
                    s=metrics(X[keep],Y[keep],group[keep])
                    H=(s['real']+1j*s['imag'])[group]
                    # Predict delta relative to the measured 200 state. Use no spatially varying parameters.
                    dz=ifourier(F*H)
                    ch=(abs(u+dz)**2-abs(u)**2) if sig=='field' else dz.real
                    for metric,w in weights.items():
                        rows.append(dict(source=source,fold=k,feature=name,mode=sig,metric=metric,
                                         measured=(w*di).sum(),predicted=(w*ch).sum()))
        print(k,flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(T/'prediction.csv',index=False)
    print(out.groupby(['source','mode','metric']).predicted.mean().unstack().round(3).to_string())
if __name__=='__main__':
    decompose()
    predict()
