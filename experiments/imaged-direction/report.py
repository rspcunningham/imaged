from paper import *
import pandas as pd

NAMES=['True objects','1×1 frozen','Alternating frozen','1×1 after pairs','Alternating after pairs']

def results():
    df=[]
    for step in ['frozen','trained']:
        a=pd.read_csv(O/(step+'.csv')); a['stage']=step
        df.append(a)
    allrows=pd.concat(df,ignore_index=True)
    rows=[]
    rng=np.random.default_rng(82753)
    for (stage,name),d in allrows.groupby(['stage','model'],sort=False):
        assert len(d)==128 and d.seed.nunique()==128
        assert np.isfinite(d.select_dtypes(include='number')).all().all()
        take=rng.integers(len(d),size=(5000,len(d)))
        def mean(col):return d[col].mean()
        def boot(col):return d[col].to_numpy()[take].mean(axis=1)
        score=1-mean('delta_mse')/mean('blind_mse')
        gain=mean('projection')/mean('blind_mse')
        skill=1-boot('delta_mse')/boot('blind_mse')
        ci=np.quantile(skill,[.025,.975])
        ci2=np.quantile(boot('correct'),[.025,.975])
        assert np.isclose(mean('wrong_mse')-mean('mse'),4*mean('projection'),rtol=.001,atol=1.e-10)
        rows.append(dict(stage=stage,model=name,rmse=mean('mse')**.5,swapped=mean('wrong_mse')**.5,
                         accuracy=mean('correct'),accuracy_lo=ci2[0],accuracy_hi=ci2[1],
                         contrast=gain,skill=score,skill_lo=ci[0],skill_hi=ci[1],pair_match=mean('pair_match'),
                         amount_changed=np.sqrt(mean('change')/mean('blind_mse'))))
    t=pd.DataFrame(rows)
    t.to_csv(O/'pair_summary.csv',index=False)
    print(t.round(6).to_string(index=False))
    raw=[]
    for stage in ['frozen','trained']:
        alt=allrows[(allrows.model=='alt')&(allrows.stage==stage)].set_index('seed')
        base=allrows[(allrows.model=='point')&(allrows.stage==stage)].set_index('seed')
        take=rng.integers(len(alt),size=(5000,len(alt)))
        def samples(a):return a.to_numpy()[take].mean(1)
        def metrics(a):
            return {'rmse':np.sqrt(samples(a.mse)),'accuracy':samples(a.correct),
                    'skill':1-samples(a.delta_mse)/samples(a.blind_mse)}
        va,vb=metrics(alt),metrics(base)
        for met in va:
            arr=va[met]-vb[met]
            lo,hi=np.quantile(arr,[.025,.975])
            r=t[t.stage==stage].set_index('model')
            raw.append(dict(stage=stage,metric=met,alt_minus_point=r.loc['alt',met]-r.loc['point',met],lo=lo,hi=hi))
    u=pd.DataFrame(raw)
    u.to_csv(O/'pair_differences.csv',index=False);print(u.round(6).to_string(index=False))
    return t.set_index(['stage','model'])

def examples(t):
    first=np.load(O/'frozen.npz');after=np.load(O/'trained.npz')
    assert np.array_equal(first['target'],after['target'])
    a=[first['target'],first['point'],first['alt'],after['point'],after['alt']]
    choices=[('frozen','calibrated'),('frozen','point'),('frozen','alt'),('trained','point'),('trained','alt')]
    cols=[ink,blue,teal,blue,teal]
    f=make(1484,955)
    text(f,24,14,'Can the model tell these two objects apart?',18.7,ink,True)
    text(f,24,53,'The same 97 images enter both rows. Only the directions assigned to those images differ. Separate copies were trained on 4,096 additional pairs.',11.9,muted)
    for i,(key,pred,color) in enumerate(zip(choices,a,cols)):
        x=150+264*i
        text(f,x+121,108,NAMES[i],12.1,color,True,'center')
        for j in (0,1):panel(f,x,149+j*245,239,pred[j],.94,.10,'bilinear')
        panel(f,x,655,239,pred[0]-pred[1],.27,-.27,'bilinear','RdBu_r')
    rule(f,931,95,1,805)
    for y,label,note in [(241,'Object A','Amplitude'),(488,'Object B','Amplitude'),(748,'A − B','Difference')]:
        text(f,24,y,label,12.7,ink,True);text(f,24,y+26,note,10.6,muted)
    text(f,24,917,'First test pair, central crop. White in the bottom row means identical predictions. Blue and red show changes on the same scale as the true difference.',11.3,muted)
    save(f,'Difference',1.35)

def metrics(t):
    f=make(1440,573)
    text(f,25,14,'What did the models learn from the pairs?',18.5,ink,True)
    text(f,25,54,'128 new pairs, two objects per pair. Each network receives the same camera images twice with different direction labels.',11.8,muted)
    rows=[('frozen','point'),('frozen','local'),('frozen','alt'),('trained','point'),('trained','alt')]
    labs=['1×1 control','3×3 per capture','Alternating','1×1 control','Alternating']
    for x,l in [(25,'Training'),(237,'Model'),(552,'Correct choice'),(835,'Amplitude error'),(1136,'Recovered change')]:
        text(f,x,114,l,12.1,muted,True)
    rule(f,25,148,1376,1)
    for i,(s,m) in enumerate(rows):
        r=t.loc[(s,m)]
        y=171+i*57+(18 if i>=3 else 0); c=colors[m]
        if i in (0,3):text(f,25,y,['Ordinary scenes','Extra pairs'][int(i==3)],12,ink,True)
        text(f,237,y,labs[i],12.4,c,True)
        text(f,553,y,f'{r.accuracy:.1%}',13.3,c,True)
        text(f,836,y,f'{r.rmse:.4f}',13.3,c,True)
        text(f,1138,y,f'{r.contrast:.2%}',13.3,c,True)
        if i==2:rule(f,25,y+47,1376,1)
    text(f,25,484,'Correct choice counts which true object each output is closer to. A model that ignores light direction scores exactly 50%. Lower amplitude error is better.',11,muted)
    text(f,25,514,'Recovered change measures how much of the true A − B difference appears in the output. A perfect answer scores 100%. Two identical outputs score 0%.',11,muted)
    save(f,'Scores')

def progress():
    t=pd.read_csv(O/'fit/train.csv')
    b=pd.read_csv(PRE/'fit/train.csv')
    assert np.array_equal(t.step,b.step) and np.array_equal(t.nseen,b.nseen)
    m=t.merge(b[['step','point','local']],on='step')
    n=np.diff(np.r_[0,m.step])
    errs=(m[['point','local','alt']]**2).mul(n,axis=0).groupby(((m.step-1)//100+1)*100).sum()/100
    f=make(1380,539)
    text(f,25,14,'Training on the original scenes',18.5,ink,True)
    text(f,25,54,'The three models see the same 40,000 crops, illumination subsets and microscope settings. No direction pairs enter these runs.',11.7,muted)
    ax=pane(f,100,158,1176,262)
    for i,name in enumerate(['point','local','alt']):
        text(f,100+i*306,108,names[name],12.5,colors[name],True)
        ax.plot(errs.index,np.sqrt(errs[name]),alpha=.2,c=colors[name],lw=.9)
        ax.plot(errs.index,np.sqrt(errs[name].rolling(5).mean()),c=colors[name],lw=2)
    ax.grid(c=gray);ax.set_ylabel('Amplitude RMSE',labelpad=9);ax.set_xlabel('Weight updates',labelpad=9)
    ax.set_xlim(0,10000)
    text(f,25,493,'Faint lines show the last 100 updates. Solid lines average the squared error over 500 updates before taking the square root.',10.7,muted)
    save(f,'Training')
if __name__=='__main__':
    t=results();examples(t);metrics(t);progress()

def pair_training():
    c=pd.read_csv(O/'tune_point_alt.csv')
    limits=pd.read_csv(O/'blind_limit.csv')
    d=c.merge(limits,on='step').iloc[2:]
    f=make(1250,493)
    text(f,24,14,'Can the models beat the best direction-blind estimate?',17.8,ink,True)
    text(f,24,55,'A model given the two true objects but no light assignments minimizes mean squared error by returning their average.',11.6,muted)
    ax=pane(f,104,155,1065,226)
    for x,key,caption,color,ls in [(102,'point','1×1 control',blue,'-'),(341,'alt','Alternating',teal,'-'),(603,'lower_bound','Best possible without direction',orange,'--')]:
        text(f,x,105,caption,12,color,True)
        ax.plot(d.step,d[key],c=color,ls=ls,lw=2,marker='o',ms=4)
    ax.set_xlim(0,2060);ax.set_ylabel('Training amplitude RMSE',labelpad=7);ax.set_xlabel('Additional updates using pairs',labelpad=8);ax.grid(c=gray)
    ax.set_xticks([0,256,512,768,1024,1280,1536,1792,2048])
    text(f,24,450,'Scores average the same batches for all curves. The first 16 updates are omitted for scale. The final test uses 128 independent pairs.',10.7,muted)
    save(f,'Pair-training')
if __name__=='__main__':pair_training()
