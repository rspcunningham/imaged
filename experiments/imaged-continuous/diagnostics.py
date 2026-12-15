"""Paired contrasts across microscope configurations. No resampling of pixels as independent measurements."""
from figures_local import *
folder=DOUT
df=DATA[DATA.case.isin(['aligned','rotate'])].copy()
f=make(1468,607)
text(f,27,16,'Does the model use the illumination coordinates?',18.2,ink,True)
text(f,27,55,'Group 9.3 intensity error across the same 24 microscopes. Lower is better. Only the continuous models accept a different number of measurements.',11.2,muted)
c=pd.read_csv(folder/'probes.csv')
raw=pd.concat([df[df.model.isin(NEW)].assign(probe='97'),c],ignore_index=True)
summ=raw.groupby(['model','probe']).finest_intensity_rmse.mean().unstack()
rectbox(f,739,101,1,404,light)
test=['97','nominal_k','wrong_angle']
for i,(columns,heads,subhead) in enumerate([
    (['49','73','97'],['49 views','73 views','97 views'],'Fewer captures with correct coordinates'),
    (test,['True','Nominal','Wrong angle'],'Same captures with different coordinates')]):
    X=27+i*739
    text(f,X,102,subhead,14,ink,True)
    for j,col in enumerate(heads):text(f,X+249+j*157,153,col,11.5,muted,True,'center')
    for t,model in enumerate(NEW):
        y=200+80*t
        text(f,X,y+9,names[model],12.1,colors[model],True)
        for j,col in enumerate(columns):
            val=summ.loc[model,col]
            a=raw[(raw.model==model)&(raw.probe==col)].finest_intensity_rmse
            x=X+249+j*157
            rectbox(f,x-69,y-4,138,62,'#eff5f7')
            text(f,x,y+3,f'{val:.3f}',14,ink,True,'center')
            text(f,x,y+33,'± '+f'{a.std():.3f}',10,muted,False,'center')
    para=(['Each subset retains the centre LED. Training included 49, 65, 81','and 97 views. The model never trained on a 73-view input.'] if not i else
        ['Nominal uses the old array coordinates. Wrong angle shuffles','directions within each ring while preserving every light’s radius.'])
    for j,l in enumerate(para):text(f,X,451+22*j,l,11,muted)
rectbox(f,27,524,1410,1,light)
text(f,27,542,'Values are means ± one standard deviation across 24 setups. The target chart is fixed. Numerical differences between models include training variation from a single run.',10.6,muted)
save(f,'Coordinates')
seed=np.random.default_rng(5278)
def contrast(s,name,ref,a,b,field):
    delta=np.array(a)-np.array(b)
    v=delta[seed.integers(len(delta),size=(5000,len(delta)))].mean(1)
    return dict(task=s,model=name,reference=ref,field=field,n=len(delta),difference=delta.mean(),lower=np.quantile(v,.025),upper=np.quantile(v,.975),less_than=int((delta<0).sum()))
r=[]
for field in ['finest_intensity_rmse','halo_percent','whole_amplitude_rmse']:
    pivot=df.pivot(index='seed',columns='model',values=field)
    for name in NEW:
        for other in MODELS:
            if name!=other:r.append(contrast('models',name,other,pivot[name],pivot[other],field))
        vals=raw[raw.model==name].pivot(index='seed',columns='probe',values=field)
        for a in ('49','73','nominal_k','wrong_angle'):
            r.append(contrast('measurement',name,a,vals['97'],vals[a],field))
pd.DataFrame(r).to_csv(folder/'paired.csv',index=False)
