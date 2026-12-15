"""Frequency localization of fitted complex-field error relative to synthetic truth."""
from metrics import *
def main():
    f=np.fft.fftfreq(G)
    cutoff=.15/.525*DX
    radius2=np.full((G,G),np.inf)
    inner=np.zeros_like(radius2,bool)
    split=json.loads((HERE/'split.json').read_text())
    for name,(kx,ky) in zip(split['fit'],np.load(HERE/'kxy.npy').T[:97]/R,strict=True):
        if int(name[4:6])<=2:
            inner |= (f[None,:]+kx)**2+(f[:,None]+ky)**2<=cutoff**2
        radius2=np.minimum(radius2,(f[None,:]+kx)**2+(f[:,None]+ky)**2)
    inside=radius2<=cutoff**2
    truth=fft2(TRUE,norm='ortho')
    def norm(z):return np.linalg.norm(z)
    rows=[]
    for path in sorted((HERE/'fits').glob('*/[0-9]*.npz')):
        step=int(path.stem)
        if step not in [50,100,200,500,750,1000]:continue
        z=fft2(np.load(path)['object'].astype(complex),norm='ortho')
        scale=np.vdot(z,truth)/np.vdot(z,z).real
        e=scale*z-truth
        row=dict(arm=path.parent.name,step=step,complex_rel=norm(e)/norm(truth),
                 outside_error_fraction=(norm(e[~inside])/norm(e))**2)
        for name,mask in [('in',inside),('out',~inside),('inner',inner),('outer',inside & ~inner)]:
            row[name+'_error']=norm(e[mask])/norm(truth)
            row[name+'_rel']=norm(e[mask])/norm(truth[mask])
            row[name+'_corr']=np.vdot(z[mask]*scale,truth[mask]).real/norm(z[mask]*scale)/norm(truth[mask])
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'tables'/'bands.csv',index=False)
    print(df.query("arm in ['A','B','F'] and step in [200,1000]").round(5).to_string(index=False))
if __name__=='__main__':main()
