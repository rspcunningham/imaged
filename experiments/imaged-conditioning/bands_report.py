"""Annular scale and phase directions, plus a restricted joint eigenproblem."""
from summarize import *
def analyse(f):
    u=np.load(f)
    ring=u['ring']
    H=u['gram']
    k=int(u['fold']);step=int(u['step'])
    assert abs(u['loss'].mean()/float(u['fit_loss'])-1)<1e-5
    g=project(H)
    tags=u['tags'].tolist()
    norms=u['norm'][1:]/u['norm'][0]
    rows=[];joint=[]
    # A coefficient of one gives the indicated fractional rescaling, a phase
    # change of 1 radian, or one entire stored movement (before normalization).
    basis={name:[name] for name in tags}
    basis.update({'all':tags[:8],'0-42':tags[:3],'43+':tags[3:8],'outer43':tags[3:7],'outer37':tags[2:7],'37-60':tags[2:6],
                  '37-46':tags[2:4],'47-60':tags[4:6],'37-82plus':tags[2:8]})
    for name,idx in groups(ring).items():
        h={a:w[idx].sum(axis=0)/len(ring) for a,w in g.items()}
        for label,keys in basis.items():
            ids=[tags.index(q) for q in keys]
            amp=np.linalg.norm(norms[ids])
            for typ in [0,1]:
                col=np.zeros(2*len(tags));col[np.array(ids)*2+typ]=1.
                out={a:col@M@col for a,M in h.items()}
                normed={a+'_relative':v/amp**2 for a,v in out.items()}
                info=dict(fold=k,step=step,views=name,band=label,
                          coordinate='phase' if typ else 'scale',relative_rms=amp)
                rows.append(dict(**info,**out,**normed))
        # Six contiguous bands 26–82. Complex coefficients on each band.
        for cut in [1,3]:
            ids=np.arange(2*cut,14)
            w=np.repeat(norms[cut:7],2)
            for setting,V in h.items():
                A=V[np.ix_(ids,ids)]/np.outer(w,w)
                e,U=np.linalg.eigh(A)
                joint.append(dict(fold=k,step=step,views=name,setting=setting,low=26 if cut==1 else 43,
                    least=e[0],greatest=e[-1],condition_GN=e[-1]/e[0],
                    **{f'energy_{tags[cut+i]}':v for i,v in enumerate((U[:,0]**2).reshape(-1,2).sum(1))}))
    return pd.DataFrame(rows),pd.DataFrame(joint)
def main():
    files=sorted((R/'cache').glob('*_bands.npz'))
    frames,spec=zip(*(analyse(f) for f in files))
    d=pd.concat(frames,ignore_index=True)
    d.to_csv(R/'tables'/'annular.csv',index=False)
    j=pd.concat(spec,ignore_index=True)
    j.to_csv(R/'tables'/'restricted.csv',index=False)
    s=d.groupby(['step','views','coordinate','band'])[['fixed','gain','offset','both','fixed_relative','both_relative']].mean().reset_index()
    for key in ['both','gain','offset']:s['drop_'+key]=100*(1-s[key]/s.fixed)
    s.to_csv(R/'tables'/'annular_pooled.csv',index=False)
    print('folds',len(files))
    print(s[(s.step==1000)&(s.views=='All')&(s.coordinate=='scale')][['band','fixed','fixed_relative','both_relative','drop_gain','drop_both']].round(6).to_string(index=False))
    print(j[(j.views=='All')&(j.step==1000)].groupby(['low','setting'])[['least','greatest','condition_GN']].mean().round(5))
if __name__=='__main__':main()
