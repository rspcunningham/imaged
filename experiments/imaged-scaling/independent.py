"""Use the 64 non-training scenes from the one-pass comparison to check transfer beyond the chart."""
import numpy as np,torch,csv,hashlib
from settings import *
from diversity import generate,FAMILIES
from render import render
from direct import Transformer
from infer import write
torch.set_num_threads(2)
with torch.inference_mode():
    nets={}
    for k in MODELS:
        a=Transformer().eval()
        a.load_state_dict(torch.load(file(k),map_location='cpu',weights_only=True))
        nets[k]=a
    ref={int(x['scene']):float(x['rmse']) for x in csv.DictReader((ORIG/'independent.csv').open()) if x['method']=='transformer'}
    hashes={r['sha256'] for r in csv.DictReader((D/'manifest8192.csv').open())}
    assert len(ref)==64 and len(hashes)==8192
    scores=[]
    for scene in range(30000,30064):
        a,p=generate(scene)
        assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest() not in hashes
        truth=torch.from_numpy(a)
        meas=render(truth,torch.exp(1j*torch.from_numpy(p)))[None]
        for k,net in nets.items():
            pred=net.predict(meas)[0]
            err=(truth-pred).square()
            rmse=float(err.mean().sqrt())
            interior=float(err[24:-24,24:-24].mean().sqrt())
            if k=='base':assert abs(rmse-ref[scene])<2e-6
            scores.append(dict(model=k,scene=scene,family=FAMILIES[scene%8],rmse=rmse,interior=interior))
        if scene%16==15:print('Scored',scene-29999,flush=True)
    write(D/'independent.csv',scores)
    for k in MODELS:
        print(k,*(np.mean([r[field] for r in scores if r['model']==k]) for field in ['rmse','interior']))
