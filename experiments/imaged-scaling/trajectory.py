"""Diagnostic only. Never select the final checkpoint using chart quality."""
from settings import *
import sys,time
import numpy as np
import torch
from infer import evaluate
torch.set_num_threads(1)
for k in sys.argv[1:] or ['long','both']:
    for at in range(5000,40000,5000):
        path=file(k,at)
        if (D/f'{k}_{at}'/'frozen.json').exists():continue
        while not path.is_file():time.sleep(10)
        evaluate(k,at)
