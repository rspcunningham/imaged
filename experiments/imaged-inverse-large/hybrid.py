"""Secondary experiment. Apply 1,000 direct gradient steps under known simulated phase."""
from bench import *
from fast import Fast
def run(name):
    assert name in ('large10','pilot10')
    a=torch.from_numpy(np.load(D/f'{name}.npy'))
    op=Fast()
    out=[]
    for step in range(1001):
        err,grad=op(a.numpy())
        if step in (0,10,50,100,200,500,1000):
            x=scores(a)
            train_err,test_err=loss(measure(a))
            assert abs(err/float(train_err)-1)<.001
            print(name,step,'halo',round(x['halo'],4),'rmse',round(x['field_rmse'],5),'error',float(train_err),flush=True)
            out.append(dict(method=name,step=step,**x,fast=err,replay=float(train_err),reserved=float(test_err)))
        if step==1000:break
        a=(a-(3*G**2)*torch.from_numpy(grad)).clamp_(0,1)
    table('refine_'+name,out)
    np.save(D/f'{name}gd.npy',a.numpy())
    chart_summary(name+'gd',a)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
