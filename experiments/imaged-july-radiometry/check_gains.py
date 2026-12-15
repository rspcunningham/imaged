"""Compare ratio constraints to actual individual LEDs and check apparent changes in gap ordering."""
from collections import defaultdict
from pathlib import Path
import csv,statistics
T=Path(__file__).resolve().parent/'tables'
def read(name):
    with (T/f'{name}.csv').open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (T/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check():
    buckets=defaultdict(list)
    for r in read('gains'):
        if r['ring'] in '456':buckets[r['arm'],r['step'],r['ring']].append(float(r['relative']))
    out=[]
    for (arm,n,j),v in buckets.items():
        out.append(dict(arm=arm,step=n,ring=j,num=len(v),min=min(v),max=max(v),median=statistics.median(v),
            mean=statistics.mean(v),below_one_percent=sum(h<.01 for h in v)))
    write('gain_distribution',out)
    g=defaultdict(dict)
    for r in read('bars'):
        if r['group']=='9' and r['scale']=='1.0' and r['shift']=='0' and r['arm'] in ['SN','paired']:
            for gap in [0,1]:
                g[r['registration'],r['step'],r['fold'],r['feature'],gap][r['arm']]=float(r[f'margin{gap}'])>0
    out=[]
    for (reg,n,k,feat,gap),v in g.items():
        out.append(dict(registration=reg,step=n,fold=k,feature=feat,gap=gap,original=int(v['SN']),constrained=int(v['paired'])))
    write('gaps',out)
    for key in ['bf','recon']:
        print(key,[(x,y,sum(q['step']=='1000' and q['registration']==key and q['original']==x and q['constrained']==y for q in out)) for x in [0,1] for y in [0,1]])
if __name__=='__main__':check()
