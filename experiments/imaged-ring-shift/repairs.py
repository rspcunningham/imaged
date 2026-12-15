"""Exploratory counterfactuals on complex Fourier coefficients, scored against the known object."""
from readouts import *
def measure(z):
    img=white(z)
    pp=np.stack([edge_curve(img,xy) for key,xy in PLAIN])
    pk=pp[:,14:28].max(1)-1
    tr=1-pp[:,26:39].min(1)
    bars=[]
    for b in M['bars']:
        if b['group']!=9:continue
        x,y,h=b['cx'],b['cy'],int(1.5*b['pitch'])
        v=np.s_[y-h:y+h+1,x-h:x+h+1];bars.append(rms(img[v]-T[v]))
    return dict(rim=pk.mean(),trough=tr.mean(),g9=np.mean(bars),rmse=rms(img-T),**{f'edge{i}':v for i,v in enumerate(pk)})
def edits(z):
    a=fft2(fieldscale(z),norm='ortho')
    yield 'all','unchanged',z
    for band,mask in [('37-60',(BIN>=37)&(BIN<=60)),('61-82',(BIN>=61)&(BIN<=82)),('83+',BIN>=83),
                      ('0-82',BIN<=82),('0-36',BIN<=36)]:
        f=a[mask];true=BASE[mask]
        C={'restore':true,'rms':f*(np.linalg.norm(true)/np.linalg.norm(f))}
        if band in ['37-60','61-82','83+']:
            C.update(magnitudes=abs(true)*np.exp(1j*np.angle(f)),phases=abs(f)*np.exp(1j*np.angle(true)))
        if band=='83+':C.update(zero=0)
        h=a.copy()
        for key,val in C.items():
            h[mask]=val
            yield band,key,ifft2(h,norm='ortho')
def run(path,pilot=False,filtertags=None):
    rows=[]
    for file in sorted((HERE/'data').glob('pos*.npz')):
        tag=file.stem
        if filtertags and tag not in filtertags:continue
        for gain in ['known','free']:
            rec=getfit(tag,gain,1000,pilot)
            if rec is None:
                assert pilot
                continue
            for b,m,z in edits(rec[0]):
                v=measure(z)
                if m=='unchanged':base=v
                rows.append(dict(tag=tag,gain=gain,band=b,repair=m,**v,drim=v['rim']-base['rim'],
                       dtrough=v['trough']-base['trough'],dg9=v['g9']-base['g9'],drmse=v['rmse']-base['rmse']))
            print(tag,gain,flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(path,index=False)
    print(d.groupby(['band','repair'])[['rim','drim','dtrough','dg9','drmse']].mean().round(4).to_string())
if __name__=='__main__':
    if '--pilot' in sys.argv:run('/tmp/angles/hybrids.csv',True,['pos+000'])
    else:run(TAB/'hybrids.csv')
