from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent
DEMO=P/'imaged-inverse-demo'
J=P/'imaged-july-whole'
ORIG=P/'imaged-direct'
MODELS=['base','long','more','both']
NAMES={'base':'Baseline','long':'More updates','more':'More scenes','both':'Both','cnn':'CNN'}
SHAPES={'base':(2048,10000),'long':(2048,40000),'more':(8192,10000),'both':(8192,40000)}
def file(k,at=None):
    if k=='cnn':return DEMO/'large_long_10000.pt'
    n,b=SHAPES[k]
    return D/f'm{n}_{b}_at{at or b}.pt'
