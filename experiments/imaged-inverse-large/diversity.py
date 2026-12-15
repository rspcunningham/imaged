"""Eight randomized families. Inputs are scene seeds, with no chart, layout or target files."""
import numpy as np
G=576
FAMILIES=['isolated_shapes','fine_lines','curving_threads','repeated_stripes','varied_transmission','textured_forms','layered_shapes','mixed_patterns']
def generate(i):
    rng=np.random.default_rng(991043+i)
    u,ri=rng.uniform,rng.integers
    f=i%len(FAMILIES)
    bg=u(.39,.71)
    amp=np.full((G,G),bg,'f')
    phase=np.zeros_like(amp)
    if f in (4,5,6,7):
        y,x=np.mgrid[:G,:G].astype('f')/G
        for _ in range(4):
            arg=2*np.pi*(u(-3,3)*x+u(-3,3)*y)+u(-3,3)
            phase+=u(-.2,.2)*np.cos(arg)
            if f in [4,5]:amp+=u(-.023,.023)*np.sin(arg)
    # Boxes, disks, gratings, rings, rounded wires, wavy boundaries, diamonds and texture.
    sets=['BBOOR', 'WWLWB', 'UUWRO', 'GGGOB','OOBRBD', 'TTDUO', 'RRDBO', 'GGBWOULD']
    count=[ri(28,84),ri(50,112),ri(40,85),ri(18,43),ri(32,78),ri(20,51),ri(35,94),ri(32,72)][f]
    for _ in range(count):
        kind=rng.choice(list(sets[f]))
        cx,cy=ri(5,G-5,2)
        theta=(np.pi*.5*ri(2)) if u()<.47 else u(0,np.pi)
        wx,wy=u(4,48,2)
        if kind in 'WU':wx,wy=u(1.4,9),u(10,75)
        if kind=='L':wx,wy=u(1.5,6),u(12,67)
        if kind=='G':
            # No triplets in the grating template. Number, width, direction and period all vary.
            num=int(rng.choice([2,4,5,6,7]))
            pitch=np.exp(u(np.log(8),np.log(33)))
            thick=u(.23,.73)*pitch
            wx,wy=((num-1)*pitch+thick)/2,u(9,58)
        pad=20
        rad=int(np.ceil(np.hypot(wx,wy)))+pad
        y0,x0=max(0,cy-rad),max(0,cx-rad)
        win=np.s_[y0:cy+rad+1,x0:cx+rad+1]
        aa,pp=amp[win],phase[win]
        yy,xx=np.indices(aa.shape,dtype='f')
        xx+=x0-cx;yy+=y0-cy
        c,s=np.float32(np.cos(theta)),np.float32(np.sin(theta))
        v,w=c*xx+s*yy,c*yy-s*xx
        if kind=='B':d=np.maximum(abs(v)-wx,abs(w)-wy)
        elif kind in 'OR':
            d=(np.sqrt((v/wx)**2+(w/wy)**2)-1)*min(wx,wy)
            if kind=='R':d=abs(d)-u(1.2,6.)
        elif kind=='D':d=(abs(v)/wx+abs(w)/wy-1)*min(wx,wy)
        elif kind=='G':
            pos=np.clip(np.rint(v/pitch+(num-1)/2),0,num-1)
            d=np.maximum(abs(v-(pos-(num-1)/2)*pitch)-thick/2,abs(w)-wy)
        elif kind=='L':
            d=np.minimum(np.maximum(abs(v)-wx,abs(w)-wy),np.maximum(abs(w-wy+wx)-wx,abs(v-wy/2)-wy/2))
        elif kind in 'UW':
            bend=u(2,15)*np.sin(w*u(.024,.16)+u(-np.pi,np.pi)) if kind=='U' else 0
            d=np.sqrt((v-bend)**2+np.maximum(abs(w)-wy,0)**2)-wx
        elif kind=='T':
            d=(np.sqrt((v/wx)**2+(w/wy)**2)-1)*min(wx,wy)
            d+=u(1,8)*np.sin(v*u(.04,.4))*np.cos(w*u(.04,.3))
        # Random phase-only and mixed structures, hard or graded opacity.
        phase_only=u()<(.17 if f in [4,5,6] else .07)
        phase_step=u(-1.1,1.1) if phase_only or u()<.16 else 0
        opacity=bg*(u(.04,1.09) if u()<(.75 if f in [4,5] else .20) else 1.e-5)
        feather=u(.6,6) if u()<(.58 if f in [4,5] else .085) else 0.
        inside=d<0
        if feather:
            alpha=np.clip(.5-d/feather,0,1)
            if phase_step:pp+=alpha*phase_step
            if not phase_only:aa+=(opacity-aa)*alpha
        else:
            if phase_step:pp[inside]+=phase_step
            if not phase_only:aa[inside]=opacity
        if kind=='T' and not phase_only:
            aa[inside]+=u(.02,.14)*np.sin(v[inside]*u(.06,.6)+u(0,6))
        if not phase_only and u()<.19:
            edge=(d>=0)&(d<20)
            height=u(.06,.39) if u()<.78 else -u(.06,.35)
            aa[edge]*=np.sqrt(1+height*np.exp(-.5*((d[edge]-u(1,11))/u(1.2,6))**2))
    np.clip(amp,1.e-6,.97,out=amp)
    return amp,phase
