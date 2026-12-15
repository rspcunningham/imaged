"""Nuisance profiling by orthogonal projection of the residual Jacobian."""
from probe import *
import pandas as pd
def project(M):
    A=M[...,:-2,:-2]
    B=M[...,:-2,-2:]
    C=M[...,-2:,-2:]
    gain=B[...,0:1]@np.swapaxes(B[...,0:1],-2,-1)/C[...,0:1,0:1]
    offset=B[...,1:]@np.swapaxes(B[...,1:],-2,-1)/C[...,1:,1:]
    both=B@np.linalg.solve(C,np.swapaxes(B,-2,-1))
    return dict(fixed=A,gain=A-gain,offset=A-offset,both=A-both)
def groups(ring):
    return {'All':ring>=0,'BF':ring<3,'DF':ring>3,**{f'R{j}':ring==j for j in np.unique(ring)}}
def analyse(f):
    arm,k,step,mode=f.stem.split('_')
    u=np.load(f)
    ring=u['ring']
    assert abs(u['loss'].mean()/float(u['fit_loss'])-1)<1e-5
    g=project(u['gram'])
    rows=[]
    for name,idx in groups(ring).items():
        h={a:w[idx].sum(axis=0)/len(ring) for a,w in g.items()}
        for j,loss in enumerate(['sqrt','intensity']):
            for q,(r,ang,xy) in enumerate(zip(u['r'],u['a'],u['xy'])):
                info=dict(arm=arm,fold=int(k),step=int(step),mode=mode,loss=loss,views=name,nled=idx.sum(),
                          q=int(r),angle=ang,x=xy[0],y=xy[1],radius=np.linalg.norm(xy),pupil=float(u['radius']))
                for coord,sl in [('amplitude',slice(2)),('phase',slice(2,None)),('joint',slice(None))]:
                    out={}
                    for a,M in h.items():
                        block=M[q,j,sl,sl]
                        # Mean differential sensitivity per unit RMS, averaged over cos and sin.
                        out[a]=2*block.trace()/len(block)
                        if a in ('fixed','both'):
                            vals=np.linalg.eigvalsh(2*block)
                            out[a+'_min']=vals.min()
                            out[a+'_max']=vals.max()
                    rows.append(dict(**info,coordinate=coord,**out))
    return pd.DataFrame(rows)
def main():
    paths=sorted((R/'cache').glob('*_*_*_*.npz'))
    d=pd.concat([analyse(path) for path in paths if path.stem.split('_')[-1] in ['lite','grid']])
    d.to_csv(R/'tables'/'gratings.csv',index=False)
    numeric=['fixed','gain','offset','both','fixed_min','both_min','fixed_max','both_max']
    s=d.groupby(['arm','step','mode','loss','views','coordinate','q'])[numeric].mean().reset_index()
    for a in ['gain','offset','both']:s['drop_'+a]=100*(1-s[a]/s.fixed)
    s.to_csv(R/'tables'/'radial.csv',index=False)
    z=s[(s.step==1000)&(s['mode']=='lite')&(s.loss=='sqrt')&s.views.isin(['All','BF','DF'])&(s.coordinate!='joint')]
    print(z.pivot(index=['coordinate','q'],columns='views',values='fixed').round(7).to_string())
    print(z[z.views=='All'][['coordinate','q','drop_gain','drop_offset','drop_both','both_min']].round(6).to_string(index=False))
if __name__=='__main__':main()
