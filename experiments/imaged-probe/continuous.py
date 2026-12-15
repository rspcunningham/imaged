"""Same paired scenes, decoder, seeds and schedule. Sample training angles continuously."""
import numpy as np
import extract
import probes
if __name__=='__main__':
    probes.OUT=extract.OUT/'continuous'
    probes.OUT.mkdir(exist_ok=True)
    train,test=extract.specs()
    angles=np.random.default_rng(17072).uniform(-180,180,len(train))
    train=[(s,float(a),disk) for (s,_,disk),a in zip(train,angles)]
    probes.ARMS=('standard','white','second','cross')
    tr=extract.build(train,18)
    te=extract.build(test,24)
    probes.experiment(tr,te,train,test)
