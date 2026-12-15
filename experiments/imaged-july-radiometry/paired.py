from cal import *
def pair(df,exp,subset=0,pad=.16,frac=.2,agg='median'):
    d=df[df['pad'].eq(pad)].copy()
    if subset:d=d[d.group==subset]
    d['pair']=d.feature.str[:3]
    d=d.merge(exp,on=['fname','feature'])
    a=d.pivot(index=['fname','ring','pair'],values=['raw','energy','area'],columns='axis').dropna()
    x=(a['energy'].X-a['energy'].Y)/a['area'].X
    y=a.raw.X-a.raw.Y
    v=pd.DataFrame(dict(x=x,y=y,xy=x*y,xx=x*x,yy=y*y)).groupby(['fname','ring']).sum().reset_index()
    v['slope']=v.xy/v.xx
    ref=df.groupby(['fname','ring'])[['left','right','clear','black']].mean().reset_index()
    ref['bf']=(ref.right+ref.clear+ref.left)/3-ref.black
    v=v.merge(ref)
    v['reliable']=v.xx>=frac*v.groupby('ring').xx.transform('max')
    v['corr']=v.xy/np.sqrt(v.xx*v.yy)
    v['relative']=v.slope/v.loc[v.ring<3,'bf'].median()
    anchors={}
    for k in range(4):
        tr=v[v.fname.isin(info(k)[0][:97])]
        bf=tr.loc[tr.ring<3,'bf'].median()
        vals={}
        for j in (4,5,6):
            p=tr[(tr.ring==j)&tr.reliable]
            assert len(p)>2
            vals[j]=(p.slope.median() if agg=='median' else p.xy.sum()/p.xx.sum())/bf
        anchors[k]=vals
    return v,anchors
def analyze():
    df=pd.read_csv(I/'measurements.csv')
    pred=pd.read_csv(I/'predictions.csv')
    v,r=pair(df,pred)
    print(v.query('reliable and ring>=4').groupby('ring').relative.describe().round(3))
    print(v.query('reliable and ring>=4').groupby('ring')['corr'].describe().round(3))
    print(r)
    v.to_csv(T/'paired_calibration.csv',index=False)
    (I/'paired.json').write_text(json.dumps(r,indent=2))
    rows=[]
    for key,settings in [('primary',{}),('group5',dict(subset=5)),('group6',dict(subset=6)),('tighter',dict(pad=0)),('wider',dict(pad=.28)),
                 ('NA145',dict(na=.145)),('NA155',dict(na=.155)),('duty45',dict(duty=.45)),('duty55',dict(duty=.55)),
                 ('loose',dict(frac=.05)),('strict',dict(frac=.5)),('pooled',dict(agg='pooled'))]:
        ep={q:settings.pop(q) for q in ('na','duty') if q in settings}
        t,u=pair(df,expected(df,**ep) if ep else pred,**settings)
        for k,a in u.items():rows.append(dict(variant=key,fold=k,**{f'ring{j}':a[j] for j in a}))
    s=pd.DataFrame(rows)
    print(s.groupby('variant').mean().round(3).to_string())
    s.to_csv(T/'paired_sensitivity.csv',index=False)
if __name__=='__main__':analyze()
