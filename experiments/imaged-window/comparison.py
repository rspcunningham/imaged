"""All five architectures alongside the previous solver and CNN."""
from figures import *
for case in ['july','syn']:
    syn=case=='syn'
    w=342
    h=w if syn else w*325/240
    f=fig(1453,102+2*(h+80))
    lab(f,22,13,('Synthetic' if syn else 'July')+'   /   From the original solver to one token per camera pixel',ink,17,True)
    lab(f,22,52,'One image origin throughout. Each network uses the same 97 views in a single pass. The solver uses its saved 1,000-update fit.',mute,11.1)
    for i,k in enumerate(['ref','original','cnn','pixel','base','wide','slide','both']):
        x=22+(w+13)*(i%4)
        y=93+(h+80)*(i//4)
        if k=='ref':
            a=get(k,case)
            label,sub,clr=('Ground truth','Known object intensity',ink) if syn else ('Centre LED','Single exposure',ink)
        elif k=='original':
            path=S/'fits/A/1000.npz' if syn else J/'original/1000.npz'
            a=abs(np.load(path)['object'].astype(complex))**2
            a/=.55**2 if syn else crop(a,white).mean()
            label,sub,clr='Original solver','1,000 updates'+('  ·  True phase' if syn else ''),'#b04c28'
        else:
            a=get(k,case)
            label,sub,clr=NAMES[k],name(k),colors[k]
        lab(f,x,y,label,clr,14,True)
        lab(f,x,y+26,sub,mute,10.6)
        if not syn:a=crop(a,rect)
        show(f,x,y+52,w,h,a,1.7 if syn else 1.3,not syn,'bilinear' if not syn and k=='ref' else 'hanning')
    save(f,('synthetic' if syn else 'July')+'-all',large=96*(576 if syn else 960)/w)
