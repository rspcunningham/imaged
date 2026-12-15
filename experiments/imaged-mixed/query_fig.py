"""Camera targets available for the user's proposed task. No trained renderer."""
from query_probe import *
from figures import make,panel,rule,text,export,ink,muted,teal,blue,read
from pairs import waves
def diagram():
    s=setup_pair(100000)
    k=s['k']
    ix=match(k)
    d=read('queries').iloc[0]
    q=int(d.matched_slot);r=ix[q]
    assert np.array_equal(ix[[q,r]],[r,q])
    x=camera(s,0)
    assert np.array_equal(x,camera(s,1))
    centre=np.linalg.norm(k[0],axis=-1).argmin()
    f=make(1430,842)
    text(f,24,16,'What would a held-out camera query teach us?',19,ink,True)
    text(f,24,56,'Test pair 001    /    Simulated targets only    /    Each column requests the same view from two different objects.',12.3,muted)
    # A wider ideal pupil with a 4× finer detector, zero background and unit gain.
    titles=['Centre light','Direction 1','Direction 2','Wide aperture']
    desc=['(0, 0)   ·   original pupil','(0.097, 0.181)','(0.181, 0.097)','(0, 0)   ·   finer detector']
    assert np.array_equal(k[0,[q,r]],[[14,26],[26,14]])
    for i,(label,what) in enumerate(zip(titles,desc)):
        l=146+i*317
        col=muted if i==0 else blue if i<3 else teal
        rule(f,l,112,5,18,col)
        text(f,l+12,110,label,14,col,True)
        text(f,l,141,what,11.6,muted)
        for j in range(2):
            if i<3:
                idx=[centre,q,r][i]
                im=x[idx if not j else ix[idx]]
                top=.5 if not i else .020
            else:
                fs,cs=waves(s,j)
                passed=np.linalg.norm(fs,axis=-1)/H<=.30
                assert np.all(passed)
                u=np.arange(96)*2*np.pi/(4*H)
                field=np.exp(1j*u[:,None]*fs[passed,1])@(cs[passed,None]*np.exp(1j*fs[passed,0,None]*u))
                im=np.abs(field)**2
                np.testing.assert_allclose(im,truth(s,j)**2,atol=1.e-6)
                top=.85
            panel(f,l,174+j*281,269,im,top,interp='bilinear')
    for j in range(2):text(f,24,296+j*281,'Object '+'AB'[j],14,ink,True)
    text(f,24,747,'Switching the object moves the visible stripes from one direction to the other. The single centre exposure stays identical.',12.1,ink,True)
    text(f,24,781,'Directions and pupil radii use cycles per original camera pixel. The pupil radius is 0.113 in the first three columns and 0.300 in the last.',10.9,muted)
    text(f,24,806,'Both directional views use the same brightness scale. The ideal wide aperture passes all waves here, with zero background and 4× finer sampling.',10.9,muted)
    export(f,'Queries')
if __name__=='__main__':diagram()
