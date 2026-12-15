"""Reproduce the two-angle experiment."""
import extract,probes
if __name__=='__main__':
    train,test=extract.specs()
    tr=extract.build(train,18)
    te=extract.build(test,24)
    probes.experiment(tr,te,train,test)
