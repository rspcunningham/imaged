"""Per-view convex fit, with frozen field and pupil, to the original training pixels."""
from pathlib import Path
import sys,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'imaged-july-comparison'))
from score import calibrate,amplitude
def evaluate(file):
    k,arm,n=file.stem.split('_')
    with np.load(file) as d:
        x,y,g,b,names=[d[m] for m in ['u','y','g','b','names']]
    for i,name in enumerate(names):
        u=x[i].astype(float)
        yy=y[i].astype(float)
        v=amplitude(yy)
        def loss(w,r):
            return ((np.sqrt(w*u+r+.01)-v)**2).mean()
        flat=max(0,v.mean()**2-.01)
        null=loss(0,flat)
        h,c=calibrate(u,yy,True)
        opt=loss(h,c)
        row=dict(fold=int(k),arm=arm,step=int(n),led=name[4:-4],training=i<18,
                 gain_opt=h,bg_opt=c,loss_opt=opt,loss_zero=null,improvement_vs_zero=100*(1-opt/null),
                 measured_mean=yy.mean(),measured_sd=yy.std(),predicted_sd=h*u.std(),
                 cov_sign=np.corrcoef(u.flatten(),v.flatten())[0,1])
        if i<18:
            current=loss(g[i],b[i])
            assert opt<=current+1e-11
            row.update(gain_saved=g[i],bg_saved=b[i],loss_saved=current,improvement_vs_saved=100*(1-opt/current),
                       grad_gain=np.mean((1-v/amplitude(g[i]*u+b[i]))*u))
        yield row
if __name__=='__main__':
    rows=[]
    for f in sorted(Path(sys.argv[1]).glob('*.npz')):
        rows.extend(evaluate(f))
    p=pd.DataFrame(rows)
    p.to_csv(D/'gain_profile.csv',index=False)
    print(p.query('step==1000 and led in ["04-03","04-05"]')[['fold','arm','led','gain_saved','gain_opt','improvement_vs_zero','improvement_vs_saved','grad_gain']].to_string(index=False))
