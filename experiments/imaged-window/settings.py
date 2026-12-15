from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent
DEMO=P/'imaged-inverse-demo'
J=P/'imaged-july-whole'
ORIG=P/'imaged-direct'
MODELS=['base','wide','slide','both','pixel']
NAMES={'base':'64 · windows','wide':'388 · windows','slide':'64 · sliding','both':'388 · sliding','pixel':'97 · per pixel','cnn':'CNN'}
DESC={'base':'2×2 patches  ·  113k params','wide':'2×2 patches  ·  3.06M params',
      'slide':'2×2 patches  ·  113k params','both':'2×2 patches  ·  3.06M params',
      'pixel':'1×1 tokens  ·  199k params','cnn':'Control  ·  116k params'}
def file(k,at=None):
    if k=='cnn':return DEMO/'large_long_10000.pt'
    return D/k/'weights.pt'
