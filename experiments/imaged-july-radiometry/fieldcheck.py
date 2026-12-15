"""Test the previous independently estimated tilt map on the paired coarse diffraction signals."""
from paired import *
def tilt(k):
    return json.loads((I/('phase.json' if k==0 else f'phase_fold{k}.json')).read_text())
def predict(df,k,sign=1.,na=.15):
    props=tilt(k)
    inputs=df[['fname','ring','kx','ky']].drop_duplicates()
    out=[]
    for f in layout().itertuples():
        tab=inputs.copy()
        for column,position,b in zip(['kx','ky'],[f.x,f.y],props['center']):
            tab[column]+=sign*(props['s']*(position*2-616)+b)/224.
        # Evaluate the diffraction integral of this specific element under its local angle.
        p=f.pitch
        n=144
        fc=na*1.12/2.7/.525
        q=(np.arange(n)+.5-n/2)*2*fc/n
        ky,kx=np.meshgrid(q,q,indexing='ij')
        aperture=(kx*kx+ky*ky<fc**2).astype(float)*(2*fc/n)**2
        A=(tab.kx if f.axis=='X' else tab.ky).values[:,None]+q
        B=(tab.ky if f.axis=='X' else tab.kx).values[:,None]+q
        v=(.5*p*np.sinc(.5*p*A)*(1+2*np.cos(2*np.pi*p*A)))**2
        h=(2.5*p*np.sinc(2.5*p*B))**2
        e=((v@aperture)*h).sum(1)
        out.extend(dict(fname=s,feature=f.feature,energy=w,clearance=(np.hypot(a,b)-fc)*224) for s,w,a,b in zip(tab.fname,e,tab.kx,tab.ky))
    return pd.DataFrame(out)
def boxstats(df,ex):
    d=df[(df['pad']==.16)&(df.ring>3)].merge(ex,on=['fname','feature'])
    d['pair']=d.feature.str[:3]
    a=d.pivot(index=['fname','ring','pair'],values=['raw','energy','area','clearance'],columns='axis').dropna()
    x=(a['energy'].X-a['energy'].Y)/a['area'].X
    y=a.raw.X-a.raw.Y
    return pd.DataFrame(dict(x=x,y=y,clearance=np.minimum(a.clearance.X,a.clearance.Y))).reset_index()
def evaluate(df,k,na=.15):
    names=info(k)[0][:97]
    df=df[df.fname.isin(names)]
    bf=df[df.ring<=2].groupby('fname')[['left','clear','right','black']].mean()
    ref=((bf.left+bf.clear+bf.right)/3-bf.black).median()
    cases={'measured':1.,'nominal':0.,'reversed':-1.}
    data={label:boxstats(df,predict(df,k,z,na)) for label,z in cases.items()}
    a=data['measured'].copy()
    # Mask any pair where the actual direct beam is near or inside the pupil.
    valid=a.clearance>2.
    for label,table in data.items():
        a[label]=table.x
    a=a[valid].copy()
    rows=[];angles=[]
    for label in data:
        for j,d in a.groupby('ring'):
            x=d[label]; y=d.y/ref
            yhat=x*(x@y)/(x@x)
            rows.append(dict(fold=k,condition=label,na=na,ring=j,n=len(d),slope=(x@y)/(x@x),corr=(x@y)/(np.linalg.norm(x)*np.linalg.norm(y)),
                  pearson=x.corr(y),relative_rmse=np.linalg.norm(yhat-y)/np.linalg.norm(y)))
            for fname,g in d.groupby('fname'):
                x=g[label];y=g.y/ref
                if x@x<1.e-22:continue
                angles.append(dict(fold=k,condition=label,na=na,ring=j,fname=fname,npairs=len(g),xx=x@x,slope=(x@y)/(x@x),corr=(x@y)/(np.linalg.norm(x)*np.linalg.norm(y))))
    return rows,angles
if __name__=='__main__':
    df=pd.read_csv(I/'measurements.csv')
    rows=[];angles=[]
    for na in [.15,.145,.155]:
        for k in range(4):
            s,t=evaluate(df,k,na)
            rows.extend(s);angles.extend(t)
    table=pd.DataFrame(rows)
    table.to_csv(T/'angle_check.csv',index=False)
    print(table[table.na==.15].groupby(['condition','ring']).mean().round(3).to_string())
    u=pd.DataFrame(angles)
    u['keep']=(u.xx>=.20*u.groupby(['condition','fold','na','ring']).xx.transform('max'))&(u.npairs>=2)
    u.to_csv(T/'angle_leds.csv',index=False)
    med=u.query('keep').groupby(['condition','na','ring','fold']).slope.median().unstack('ring')
    print(med.groupby(level=[0,1]).mean().round(3))
