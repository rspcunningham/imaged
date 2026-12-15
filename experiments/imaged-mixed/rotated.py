"""Additional test of the same frozen models on rotated analytic plane waves."""
from evaluate import *
from pairs import camera, truth, setup_pair, H

def turn(s,angle):
    a=np.deg2rad(angle)
    rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    if angle%90==0:rot=np.rint(rot).astype('int64')
    moved=s.copy()
    for name in ('refs','high','k'):moved[name]=s[name]@rot
    for j in range(2):
        f=np.vstack([s['refs'],s['high'][j]])
        q=np.vstack([moved['refs'],moved['high'][j]])
        for sign in (1,-1):
            seen=lambda k,z:np.linalg.norm(k[:,None]+sign*z,axis=-1)<=s['cutoff']
            assert np.array_equal(seen(s['k'][j],f),seen(moved['k'][j],q))
    x=camera(moved,0);v=camera(moved,1)
    delta=np.abs(x-v).max()
    assert delta<=1e-7
    target=np.stack([truth(moved,j)[24:-24,24:-24] for j in (0,1)])
    k=moved['k'].astype('f')/H
    np.testing.assert_allclose(np.linalg.norm(k[0],axis=-1),np.linalg.norm(k[1],axis=-1),atol=1e-7)
    return x,k,target,delta

@torch.inference_mode()
def rotated(nets):
    test=np.load(DIR/'results/direction-128.npz')
    frames,meta,truths=test['intensity'],test['kxy'],test['amplitude']
    samples=[setup_pair(100000+i) for i in range(128)]
    rows=[];examples={}
    for angle in (0,22.5,45,90):
        start=time.time()
        for i in range(0,128,4):
            inputs=[];coords=[];targets=[];errors=[]
            for j in range(i,i+4):
                x,k,t,err=turn(samples[j],angle)
                if angle==0:
                    assert np.array_equal(x,frames[j]) and np.array_equal(k,meta[j]) and np.array_equal(t,truths[j])
                if angle in (22.5,45):
                    freq=samples[j]['high']
                    a=np.deg2rad(angle)
                    u=freq@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
                    assert np.min(np.linalg.norm(u-np.rint(u),axis=1))>1e-5
                inputs.extend([x,x]);coords.extend(k);targets.append(t);errors.append(err)
            x=(torch.from_numpy(np.stack(inputs))+.01).sqrt()
            k=torch.from_numpy(np.stack(coords))
            if i==0: examples[f"target_{angle}"]=targets[0]
            for name,net in nets.items():
                hat=orig.inner(net,x,k).clamp(0,1).numpy()
                if i==0: examples[f"{name}_{angle}"]=hat[:2]
                for j in range(4):
                    rows.append(dict(seed=100000+i+j,angle=angle,model=name,
                        max_camera_error=errors[j],**score_twin(hat[j*2:j*2+2],targets[j])))
        print('angle',angle,'done',round(time.time()-start,1),flush=True)
    store_csv('rotated',rows)
    np.savez_compressed(RES/'rotation_images.npz',**examples)
if __name__=='__main__':
    torch.set_num_threads(int(os.environ.get('ROTATE_THREADS',3)))
    rotated(load())
