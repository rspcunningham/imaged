"""Repeat first chart deletion in each direction to display the before/after crops."""
from evaluate import *
torch.set_num_threads(1)
@torch.inference_mode()
def run():
    nets=load()
    a,p=[np.load(ch.P/'imaged-synthetic/truth.npz')[v] for v in ('amplitude','phase')]
    k,c,ab=ch.camera_setup('aligned',592300)
    out={}
    with np.load(RES/'aligned_592300.npz') as f:
        for ax,erase,mid,chip,obj,detail in ch.fine_rois():
            ta=a.copy()
            ta[erase]=.55
            new=ch.simulate(ta,p,k,c,ab)[(slice(None),)+chip].contiguous()
            out[ax+'ref']=np.stack([z[obj][detail] for z in [a,ta]])
            for key,net in nets.items():
                old=f[key][obj]
                changed=ch.predict(net,new,k)
                out[ax+key]=np.stack([old[detail],changed[detail]])
                delta=float(((changed[mid[obj]]/.55)**2).mean()-((old[mid[obj]]/.55)**2).mean())
                row=next(r for r in csv.DictReader((RES/'deletions.csv').open()) if r['seed']=='592300' and r['model']==key and r['axis']==ax)
                assert abs(delta-float(row['delta']))<1e-5
    np.savez_compressed(RES/'deleted_images.npz',**out)
    print('Reproduced all eight first-setup deletion effects')
if __name__=='__main__':run()
