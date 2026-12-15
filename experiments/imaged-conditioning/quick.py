"""Concise running checks."""
from probe import *
grams=[]
for path in (R/'cache').glob('*1000_lite.npz'):
    p=np.load(path)
    grams.append(p['gram'][:,:,0])
if grams:
    M=np.stack(grams)
    scale=M[...,4:,4:]
    zx=M[...,:4,4:]
    delta=zx@np.linalg.solve(scale,np.swapaxes(zx,-1,-2))
    print('Available',len(grams),'folds')
    for name,sl in [('amplitude',slice(2)),('phase',slice(2,4))]:
        A=np.trace(M[...,sl,sl],axis1=-1,axis2=-2)
        Q=np.trace(delta[...,sl,sl],axis1=-1,axis2=-2)
        BF=A[:,:16].sum(1).mean(0)/97
        DF=A[:,16:].sum(1).mean(0)/97
        drop=Q.sum(1).mean(0)/97
        for r in np.unique(p['r']):
            sel=p['r']==r
            a,b,d=BF[sel].mean(),DF[sel].mean(),drop[sel].mean()
            print(name,r,'fixed %.6g bf %.6g df %.6g drop %.3f%%'%(a+b,a,b,100*d/(a+b)))
