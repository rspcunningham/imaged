"""Descriptive inference-only diagnostics for the learned corrections."""
from infer import *
@torch.no_grad()
def compare():
    rows=[]
    for key,n in [('syn',144),('july',360)]:
        ph=Physics(n)
        y=torch.from_numpy(np.load(DEMO/'views.npy' if key=='syn' else J/'observations.npy'))
        c=torch.from_numpy(np.load(D/f'{key}_cnn.npy'))
        if key=='syn':
            descent=-ph.grad(c,y).real
        else:
            descent=torch.from_numpy(np.load(D/'feedback.npz')['direction'])
        def objective(x):
            return error(ph.render(x.to(torch.complex64)),y)
        loss0=objective(c)
        for k in ['iter','cold']:
            for step in [1,8]:
                a=torch.from_numpy(np.load(D/f'{key}_{k}_{step}.npy'))
                delta=a-c
                cos=float((descent*delta).sum()/(descent.norm()*delta.norm()))
                change=objective(a)
                rows.append(dict(chart=key,model=k,step=step,nominal_initial_mse=loss0,nominal_final_mse=change,change_percent=100*(change/loss0-1),cos_initial_descent=cos))
                print(rows[-1],flush=True)
    write('agreement',rows)
if __name__=='__main__':compare()
