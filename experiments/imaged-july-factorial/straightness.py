"""Score straightness of the recovered fringes. No new fit of the object."""
from metrics import *
from scipy.optimize import minimize_scalar
EXTRA=['tilt','curve','seed','zero']
def straight(im,b):
    u,g,s=profile(im,b)
    v=np.linspace(-.6,.6,len(s))
    use=(u>=-1)&(u<1)
    h=s[:,use]
    q=-2*(h@np.exp(-2j*np.pi*u[use]))/use.sum()
    amp=abs(q)
    def rms(q):
        return b.pitch/(2*np.pi)*np.sqrt(np.average(np.angle(q/q.mean())**2,weights=amp))
    tilt=minimize_scalar(lambda a:-abs((q*np.exp(2j*np.pi*a*v)).mean()),bounds=[-.35,.35],method='bounded').x
    rem=q*np.exp(2j*np.pi*tilt*v)
    return dict(feature=b.name,amp=amp.mean(),axis_rms=rms(q),bend_rms=rms(rem),tilt_deg=np.rad2deg(np.arctan(tilt)),
                phase_consistency=abs(q.mean())/amp.mean(),stripe_fit=.5*abs(q.mean())**2/h.var(),
                center=b.pitch*np.angle(q.mean())/(-2*np.pi))
def gather():
    rows=[]; mode_scores=[]
    for base in [D,D/'separation']:
        for p in sorted((base/'fits').glob('fold*/*/[012]*.npz')):
            arm=p.parent.name;fold=int(p.parent.parent.name[-1]);step=int(p.stem)
            if not p.with_suffix('.check').exists():continue
            init=dict(arm=arm,fold=fold,step=step)
            im=intensity(np.load(p)['object'])
            for ref,layout in LAYOUTS.items():
                for b in layout.itertuples():
                    if b.name.startswith('9'):rows.append(dict(**init,registration=ref,**straight(im,b)))
            if arm in EXTRA+['A','B'] and step==200:
                measures=calc_field(p)[0]
                trace=pd.read_csv(p.parent/'trace.csv').query('step==200').iloc[0]
                check=json.loads(p.with_suffix('.check').read_text())
                mode_scores.append(dict(**init,**check,**{k:trace[k] for k in ['dx','dy','curve']},
                    **{k:measures[k] for k in ['halo','local','gaps','fine_gaps','fine_corr','fine_gaps05','corr','alt_gaps']}))
    a=pd.DataFrame(rows)
    a.to_csv(T/'straightness.csv',index=False)
    keys=['arm','fold','step']
    records=[]
    for ref in ['bf','recon']:
        for r in ['9','9.3']:
            q=a[a.registration.eq(ref)&a.feature.str.startswith(r)]
            z=q.groupby(keys).mean(numeric_only=True).reset_index()
            z['registration']=ref;z['region']=r
            records.append(z)
    s=pd.concat(records,ignore_index=True)
    s.to_csv(T/'straight_by_run.csv',index=False)
    z=s[(s.registration=='bf')&(s.region=='9.3')]
    m=pd.DataFrame(mode_scores).merge(z,on=keys)
    m.to_csv(T/'alignment_decomposition.csv',index=False)
    m.groupby('arm').mean(numeric_only=True).to_csv(T/'alignment_means.csv')
    q=s[s.arm.isin(arms)].copy()
    q['explicit']=q.arm.str.contains('A')
    q['pair']=q.arm.str.replace('A','',regex=False).replace('B','')
    id_cols=['step','registration','region','fold','pair']
    no=q[~q.explicit].set_index(id_cols)
    yes=q[q.explicit].set_index(id_cols)
    both=no.join(yes,how='inner',lsuffix='_off',rsuffix='_on').reset_index()
    both.to_csv(T/'straight_pairs.csv',index=False)
    metrics=['axis_rms','bend_rms','stripe_fit','amp','phase_consistency']
    total=[]
    for (n,r,ref),q in both.groupby(['step','region','registration']):
        for v in metrics:
            off=q[v+'_off'];on=q[v+'_on']
            total.append(dict(step=n,region=r,registration=ref,metric=v,N=len(q),off=off.mean(),on=on.mean(),lower=(on<off).sum(),higher=(on>off).sum()))
    ts=pd.DataFrame(total)
    ts.to_csv(T/'straight_effects.csv',index=False)
    print(ts.query('registration=="bf" and region=="9.3"').round(3).to_string(index=False))
    print(m.groupby('arm')[['halo','gaps','fine_gaps','axis_rms','bend_rms','stripe_fit']].mean().round(3))
if __name__=='__main__':gather()
