"""Break down the fitted gain using the exact square-root-loss score equations."""
from extract import *
from scipy.optimize import minimize
def profile(u,y):
    # For positive gain and background use weighted least squares at the optimum.
    scale_y=y.mean(); scale_u=u.mean()
    target=np.sqrt(np.maximum(y+.01,0))
    def evalz(z):
        h=scale_y*z[0]/scale_u; c=scale_y*z[1]
        value=np.sqrt(h*u+c+.01)
        res=value-target
        grad=res/value
        return np.mean(res**2)*1e4, np.array([(grad*u).mean()/scale_u,grad.mean()])*scale_y*1e4
    m=minimize(evalz,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(0.,None),(0.,None)],options={'gtol':1e-11,'ftol':1.e-15})
    assert abs(m.jac).max()<2e-6 and min(m.x)>0,m
    return m.x[0]*scale_y/scale_u,m.x[1]*scale_y
def run():
    d=np.load(T/'replay.npz')
    rows=[]
    for prefix in [n.split('_')[0] for n in d.files if n.endswith('_unit') and n!='dn_per_unit']:
        for i,(u,y,g,b) in enumerate(zip(d[prefix+'_unit'],d['y'],d[prefix+'_gain'],d[prefix+'_offset'])):
            u,y=u.astype(float),y.astype(float)
            h,c=profile(u,y)
            corrected=np.maximum(y,-.01)
            s=np.sqrt(h*u+c+.01)
            w=1/(s*(s+np.sqrt(corrected+.01)))
            w/=w.sum()
            def center(v):return v-(w*v).sum()
            def std(v):return np.sqrt((w*center(v)**2).sum())
            cor=(w*center(u)*center(corrected)).sum()/std(u)/std(corrected)
            gain=cor*std(corrected)/std(u)
            assert abs(gain/h-1)<1.e-5
            conv=float(d['dn_per_unit'])
            rows.append(dict(model=prefix,led=['04-03','04-15'][i],saved_gain=g,bg_DN=b*conv,opt_gain=h,opt_bg_DN=c*conv,
                             model_mean_DN=u.mean()*conv,model_sd_DN=u.std()*conv,observed_mean_DN=y.mean()*conv,
                             observed_sd_DN=y.std()*conv,predicted_mean_DN=(u.mean()*g+b)*conv,
                             corr=cor,w_data_sd=std(corrected)*conv,w_model_sd=std(u)*conv,recomputed=gain,clipped=(y<-.01).sum()))
    a=pd.DataFrame(rows)
    a.to_csv(T/'decomposition.csv',index=False)
    print(a.round(5).to_string(index=False))
    diff=a[a.model=='geometry'].set_index('led')
    print(diff.select_dtypes('number').iloc[1]/diff.select_dtypes('number').iloc[0])
if __name__=='__main__':run()
