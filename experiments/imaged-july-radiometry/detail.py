"""Check if better held-out scores reflect better within-pattern intensity structure."""
from geometry import *
from score import amplitude
from local import boxes,support
import csv,statistics
T=D/'tables'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def rect(cx,cy,p):
    r=1.25*p
    x,y=np.ceil((np.array((cx,cy))-r-1.5)/4).astype(int)
    x1,y1=np.ceil((np.array((cx,cy))+r-1.5)/4).astype(int)
    return np.s_[y:y1,x:x1]
def run():
    query={}
    for r in read(D/'inputs'/'bf.csv'):
        if not r['name'].startswith('9'):continue
        label=r['name']
        q=rect(*[float(r[k]) for k in ('x','y','pitch')])
        assert not support[q].any()
        query['registered',label]=q
        query['original',label]=boxes['g9e'+label[2]+label[-1]]
    rows=[]
    cache={}
    for k in range(4):
        src=J/'inputs'/f'fold{k}'
        m=json.loads((src/'meta.json').read_text())
        obs=np.load(src/'observed.npy',mmap_mode='r')
        ratio=m['train_scale']/m['center_scale']
        leds=read(T/'led.csv')
        for a in leds:
            if int(a['fold'])!=k or a['arm'] not in ['SN','paired']:continue
            key=(k,a['arm'],int(a['step']))
            if key not in cache:
                f=D/'cache'/f'fold{k}'/a['arm']/('%04d.npy'%key[-1])
                if a['arm']=='SN' and not f.exists():f=J/'cache'/f'fold{k}'/'SN'/('%04d.npy'%key[-1])
                if not f.exists():continue
                cache[key]=np.load(f,mmap_mode='r')
            i=m['withhold'].index(a['filename'])
            if int(a['ring'])<4:continue
            old=[]
            for (registration,name),q in query.items():
                meas=amplitude(obs[97+i][q].astype(float)*ratio)
                pred=amplitude(cache[key][i][q].astype(float).clip(min=0)*float(a['gain'])+float(a['offset']))
                resid=pred-meas
                # Exact decomposition of squared amplitude error into offset and variation.
                avg=resid.mean()**2
                spatial=resid.var()
                target=meas-meas.mean()
                fit=pred-pred.mean()
                denom=np.linalg.norm(fit)*np.linalg.norm(target)
                corr=np.sum(target*fit)/denom if denom>1.e-16 else 0.
                rows.append(dict(fold=k,step=key[-1],arm=a['arm'],filename=a['filename'],ring=int(a['ring']),region=registration,
                    feature=name,total=avg+spatial,mean_error=avg,centered=spatial,spatial_correlation=corr,predicted_sd=pred.std(),measured_sd=meas.std()))
                if registration=='original':old.append(avg+spatial)
            assert np.isclose(np.mean(old),float(a['g9']),rtol=1.e-6,atol=1.e-14)
    write('detail',rows)
    report(rows)
def write(name,rows):
    with (T/f'{name}.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def report(rows):
    from collections import defaultdict
    g=defaultdict(list)
    for row in rows:g[row['step'],row['region'],row['arm'],row['filename']].append(row)
    res=[]
    for n in [200,500,1000]:
        for key in ['original','registered']:
            names=sorted(label for step,loc,arm,label in g if step==n and loc==key and arm=='paired')
            if len(names)!=108:continue
            for subset in ['all','ring4','ring5','ring6','9.1 X','9.1 Y','9.2 X','9.2 Y','9.3 X','9.3 Y']:
                sel=names if not subset.startswith('ring') else [x for x in names if x[5]==subset[-1]]
                for metric in ['total','mean_error','centered','spatial_correlation','predicted_sd','measured_sd']:
                    def value(arm):
                        return np.array([np.mean([q[metric] for q in g[n,key,arm,label] if not subset.startswith('9.') or q['feature']==subset]) for label in sel])
                    x,y=value('SN'),value('paired')
                    signed=metric=='spatial_correlation'
                    res.append(dict(step=n,region=key,subset=subset,metric=metric,baseline=x.mean(),constrained=y.mean(),
                        n=len(x),lower=sum(y<x),pct_change=(y.mean()/x.mean()-1)*100 if not signed else '',delta=y.mean()-x.mean()))
    write('detail_summary',res)
    for a in res:
        if a['subset']=='all' and a['step']>=500:
            print(a['step'],a['region'],a['metric'],'%.7f %.7f'%(a['baseline'],a['constrained']),round(a['pct_change'],3) if a['pct_change']!='' else '',a['lower'])
if __name__=='__main__':run()
