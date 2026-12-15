"""Paired differences, incidence and sensitivity to fixed chart positions."""
from pathlib import Path
import csv,statistics as stats
from collections import defaultdict
D=Path(__file__).resolve().parent;T=D/'tables'
def read(name):
    with (T/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def report():
    a=read('object')
    original={(row['fold'],row['step']):row for row in a if row['arm']=='SN'}
    attrs=['halo','trough','local','gap','white_cv','loss','band_rms','gm4','gm5','gm6','ratio4','ratio5','ratio6','margin','ordered','gaps','cosine','magnitude','corr','phase_error','pixelcorr','Square','8.1 Y','8.6 Y']
    p=[]
    for n in ('200','500','1000'):
        for arm in ('paired','geometry','rigid'):
            v=[row for row in a if row['step']==n and row['arm']==arm]
            if not v:continue
            print(n,arm,len(v))
            for key in attrs:
                x=[float(original[row['fold'],n][key]) for row in v]
                y=[float(row[key]) for row in v]
                m,l=stats.mean(x),stats.mean(y)
                rec=dict(arm=arm,step=n,metric=key,baseline=m,new=l,difference=l-m,
                    percent_change=100*(l/m-1) if m else '',lower=sum(j<i for i,j in zip(x,y)),folds=len(v))
                p.append(rec)
                if n=='1000' or n=='500' and arm=='paired':
                    print(f"{key:12} {m:8.5f} -> {l:8.5f}   {rec['lower']} lower")
    with (T/'paired_results.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(p[0]));w.writeheader();w.writerows(p)
    b=read('bars')
    g=defaultdict(list)
    for r in b:
        if r['group']!='9':continue
        g[r['step'],r['arm'],r['registration'],r['shift'],r['scale'],r['feature']].append(r)
    for n in ('500','1000'):
        for key in sorted(g):
            step,arm,reg,shift,scale,feature=key
            if step!=n or arm!='paired' or shift!='0' or scale!='1.0':continue
            d=g[key];ref=g[step,'SN',reg,shift,scale,feature]
            print(step,reg,feature,'profile corr, gap count, amplitude',[(round(stats.mean(float(u[s]) for u in h),3)) for s in ['corr','gaps','magnitude'] for h in [ref,d]])
    for r in read('led_summary'):
        if r['step'] not in ('500','1000'):continue
        if (r['metric'],r['subset']) not in [('mse','df'),('g9','df'),('mse','all'),('edge','all'),('mse','bf')]:continue
        print(r['step'],r['arm'],r['metric'],r['subset'],*(f"{float(r[q]):.3f}" for q in ['change','median','omit_min','omit_max']),r['better'],r['n'],r['lower_folds'])
if __name__=='__main__':report()
