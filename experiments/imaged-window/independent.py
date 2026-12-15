"""Use the 64 non-training scenes from the one-pass comparison to check transfer beyond the chart."""
import numpy as np,torch,csv,hashlib
from settings import *
from diversity import generate,FAMILIES
from render import render
from network import Network
from infer import write
from reconstruct import load_model
torch.set_num_threads(2)
with torch.inference_mode():
    nets={}
    for k in MODELS:
        a=Network(k).eval()
        a.load_state_dict(torch.load(file(k),map_location='cpu',weights_only=True))
        nets[k]=a
    cnn=load_model()
    ref_cnn={int(x["scene"]):float(x["rmse"]) for x in csv.DictReader((ORIG/"independent.csv").open()) if x["method"]=="cnn"}
    ref={int(x['scene']):float(x['rmse']) for x in csv.DictReader((ORIG/'independent.csv').open()) if x['method']=='transformer'}
    hashes={r['sha256'] for r in csv.DictReader((D/'manifest.csv').open())}
    assert len(ref)==64 and len(hashes)==2048
    scores=[]
    for scene in range(30000,30064):
        a,p=generate(scene)
        assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest() not in hashes
        truth=torch.from_numpy(a)
        meas=render(truth,torch.exp(1j*torch.from_numpy(p)))[None]
        for k in MODELS+["cnn"]:
            pred=(cnn(meas) if k=="cnn" else nets[k].predict(meas))[0]
            err=(truth-pred).square()
            rmse=float(err.mean().sqrt())
            interior=float(err[24:-24,24:-24].mean().sqrt())
            if k=='cnn':assert abs(rmse-ref_cnn[scene])<2e-6
            if k=='base':assert abs(rmse-ref[scene])<2e-6
            scores.append(dict(model=k,scene=scene,family=FAMILIES[scene%8],rmse=rmse,interior=interior))
        if scene%16==15:print('Scored',scene-29999,flush=True)
    write(D/'independent.csv',scores)
    for k in MODELS+["cnn"]:
        print(k,*(np.mean([r[field] for r in scores if r['model']==k]) for field in ['rmse','interior']))
