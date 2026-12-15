"""Evaluate independent validation pairs at milestones without selecting checkpoints."""
from challenge import *
from charts import camera_setup,predict,wrong,score
torch.set_num_threads(1)
vld=[pair(200000+j)[:3] for j in range(32)]
t=np.load(P/'imaged-synthetic/truth.npz')
k,c,ab=setup(890087,'rotate'); y=simulate(t['amplitude'],t['phase'],k,c,ab)
_,mix,_=wrong(k,890087,'rotate')
@torch.inference_mode()
def evaluate(name,step):
    net=model(name).eval()
    rows=[]
    for x,kk,t in vld:
        xx=(torch.from_numpy(x)[None].expand(2,-1,-1,-1)+.01).sqrt()
        z=inner(net,xx,torch.from_numpy(kk)).clamp(0,1).numpy()
        rows.append(dict(model=name,**compare(z,t[:,24:-24,24:-24])))
    summarize(rows)
    def mean(key):return np.mean([r[key] for r in rows])
    pred=predict(net,y,k)
    altered=predict(net,y,mix)
    assert np.isfinite(pred).all()
    a=score(pred); b=score(altered)
    result=dict(model=name,step=step,rmse=mean('mse')**.5,gain=mean('projection')/mean('blind_mse'),
        skill=1-mean('delta_mse')/mean('blind_mse'),correct=mean('correct'),paired=mean('pair_match'),
        chart=a['finest_intensity_rmse'],shuffle=b['finest_intensity_rmse'],halo=a['halo_percent'])
    print(result,flush=True)
    return result
if __name__=='__main__':
    out=[]
    for step in (1000,3000,5000,7000,9000,10000):
        while not (O/'fit/step').exists() or int((O/'fit/step').read_text())<step:time.sleep(3)
        if int((O/'fit/step').read_text())!=step:continue
        out.append(evaluate('alt',step))
        if step==1000:
            for name in ('point','local'):out.append(evaluate(name,10000))
        write('validation.csv',out)
