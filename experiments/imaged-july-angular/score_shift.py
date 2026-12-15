from decompose import *
def score(path):
    d=np.load(path/'shifts.npz')
    rows=[]
    for key in d.files:
        if key in ['training','y']:continue
        model,setting=key.split('_')
        for i,(u,y) in enumerate(zip(d[key].astype(float),d['y'].astype(float))):
            g,b=profile(u,y)
            target=np.sqrt(np.maximum(y+.01,0))
            loss=((np.sqrt(u*g+b+.01)-target)**2).mean()
            rows.append(dict(model=model,setting=setting,training=d['training'][i],led=f'04-{i:02}',i=i,gain=g,bg=b,loss=loss,
                     measured_sd=y.std(),predicted_sd=u.std(),measured_mean=y.mean(),predicted_mean=u.mean(),corr=np.corrcoef(y.ravel(),u.ravel())[0,1]))
    a=pd.DataFrame(rows)
    a.to_csv(T/'shift.csv',index=False)
    print(a[a.i.isin([3,15])].round(6).to_string(index=False))
    for name,f in a.groupby(['model','setting']):
        z=f.set_index('i').select_dtypes('number')
        print(name,'pair ratio g & sd',(z.loc[15]/z.loc[3])[['gain','predicted_sd']].values.round(3),'mean loss',f.loss.mean(),'all log std',np.log(f.gain).std(),'corr SD',np.corrcoef(f.predicted_sd,f.measured_sd)[0,1].round(3))
if __name__=='__main__':score(Path(sys.argv[1]))
