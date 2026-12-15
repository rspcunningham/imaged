from extract import *
r=pd.read_csv(T/'captures.csv')
z=np.load(T/'tiles.npz')
assert np.array_equal(z['led'],r.led)
raw=z['raw'].astype(float)
v=np.arange(14,1232,28)
X,Y=np.meshgrid(v,v)
q=json.loads((T/'bf_prediction.json').read_text())
def distance(x,y,vs=r,flip=1):
    dx=(q['center'][0]+q['s']*(x-616))*flip
    dy=(q['center'][1]+q['s']*(y-616))*flip
    return np.hypot(vs.kx.values[:,None,None]+dx,vs.ky.values[:,None,None]+dy)
rho=distance(X,Y)
ratio=raw/raw[0].clip(.5)*12/r.exposure_ms.values[:,None,None]
clear=raw[0]>140
def corr(u,v):return np.corrcoef(u.ravel(),v.ravel())[0,1]
def summarize():
    out=[];rows=[]; bins=[]
    arc=pd.read_csv(T/'crop_arcs.csv').query('ring==2 and model=="observed"').iloc[0]
    for ring in [1,2,4,5,6]:
        sel=r.ring.values==ring
        f=r[sel]
        n=len(f)//2
        assert np.allclose(f.kx.values[:n],-f.kx.values[n:]) and np.allclose(f.ky.values[:n],-f.ky.values[n:])
        u=raw[sel][:n];v=raw[sel][n:]
        a=rho[sel][:n];b=rho[sel][n:]
        d=a-b
        intensity=v-u
        obs=f.crop.values
        shift=distance(*C,f)[:,0,0]
        distance_local=np.hypot(f.kx.values+arc.dx,f.ky.values+arc.dy)
        delta=shift[:n]-shift[n:]
        truth=obs[n:]-obs[:n]
        for i in range(n):
            aa=(d[i]>6)&clear;bb=(d[i]<-6)&clear
            rows.append(dict(ring=ring,A=f.led.iloc[i],B=f.led.iloc[i+n],crop_A=obs[i],crop_B=obs[i+n],
                crop_distance_A=distance_local[i],crop_distance_B=distance_local[i+n],
                crop_only_correct=int((distance_local[i]-distance_local[i+n])*truth[i]>0),
                distance_A=shift[i],distance_B=shift[i+n],closer_is_brighter=int(delta[i]*truth[i]>0),
                median_B_minus_A_nearer_B=np.median(intensity[i,aa]),median_B_minus_A_nearer_A=np.median(intensity[i,bb]),
                n_nearer_A=bb.sum(),n_nearer_B=aa.sum()))
        for label,mask in [('all',np.ones_like(clear)),('clear',clear),('clear100',raw[0]>100),
                            ('clear160',raw[0]>160),('clear180',raw[0]>180),
                            ('crop', (X>=400)&(X<624)&(Y>=248)&(Y<472))]:
            for thresh in ([0,2,4,6,8,10] if label=='clear' else [0,6]):
                ok=mask&(abs(d)>thresh)
                cnt=ok.sum((1,2))
                win=(ok&(intensity*d>0)).sum()
                best=np.maximum((ok&(intensity>0)).sum((1,2)),(ok&(intensity<0)).sum((1,2))).sum()
                rev=0; both=0
                for i in range(n):
                    ys=intensity[i][ok[i]&(d[i]>0)]
                    xs=intensity[i][ok[i]&(d[i]<0)]
                    if len(xs) and len(ys):
                        both+=1;rev+=int(np.median(ys)>0 and np.median(xs)<0)
                out.append(dict(ring=ring,subset=label,threshold=thresh,tiles=mask.sum(),pairs=n,eligible=cnt.sum(),hits=win,
                    accuracy=win/cnt.sum() if cnt.sum()>0 else np.nan,constant_best=best/cnt.sum() if cnt.sum()>0 else np.nan,
                    both_sides=both,reversals=rev,crop_correct=(delta*truth>0).sum(),
                    crop_log_corr=corr(-shift,np.log(obs))))
        dist=rho[sel][:,clear];e=ratio[sel][:,clear]
        for l in range(0,74,2):
            z=e[(dist>=l)&(dist<l+2)]
            if len(z)>0:
                bins.append(dict(ring=ring,start=l,stop=l+2,n=len(z),p10=np.percentile(z,10),median=np.median(z),p90=np.percentile(z,90)))
    result=pd.DataFrame(out)
    result.to_csv(T/'direction.csv',index=False)
    pd.DataFrame(rows).to_csv(T/'pairs.csv',index=False)
    pd.DataFrame(bins).to_csv(T/'distance.csv',index=False)
    print(result.query('subset in ["clear","all"] and threshold in [0,6]').round(4).to_string(index=False))
    print('shift ranges on training crop')
    for led in ('04-03','04-15'):
        a=distance(np.array([400,623,400,623]),np.array([248,248,471,471]),r[r.led==led])
        print(led,a)
    g=pd.read_csv(T/'shift.csv')
    w=[]
    for (model,tag),s in g.groupby(['model','setting']):
        for name,ix in [('train',s.training),('withheld',~s.training),('all',s.i>=0)]:
            h=s[ix];v=h.gain.to_numpy()
            p=h.set_index('i')
            w.append(dict(model=model,shift=tag,group=name,n=len(h),log_std=np.log(v).std(ddof=1),loss=h.loss.mean(),
                     gain_ratio=p.gain[15]/p.gain[3] if 3 in p.index else np.nan,
                     unit_sd_ratio=p.predicted_sd[15]/p.predicted_sd[3] if 3 in p.index else np.nan))
    w=pd.DataFrame(w)
    w['loss_change_pct']=100*(w.loss/w.groupby(['model','group']).loss.transform('first')-1)
    assert (w.groupby(['model','group'])['shift'].first()=='fixed').all()
    w.to_csv(T/'shift_summary.csv',index=False)
    print(w[w.model=='geometry'].round(5).to_string(index=False))
if __name__=='__main__':summarize()
