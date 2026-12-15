"""Plot effective measurement geometries using the simulator metadata."""
from figures_local import *
O=D/'out'
a=np.load(O/'test_setups.npy')
j=np.r_[.15*1.12/(.525*2.7),np.zeros(3),np.load(P/'imaged-synthetic/kxy.npy')[:,:97].T.ravel()]
f=make(1460,527)
text(f,29,14,'Which illumination coordinates did we test?',18,ink,True)
text(f,29,54,'Each dot is one exposure. The shaded disk is the central lens opening in frequency space. Every panel shows the same scale in cycles per camera pixel.',11.2,muted)
for i,(s,desc,row) in enumerate([('July','Nominal coordinates',j),('Setup 01','Perturbed positions',a[0]),('Setup 13','Rotated and perturbed',a[12]),('Spiral 01','Layout absent from training',a[24])]):
    x=28+353*i
    text(f,x,107,s,14.2,ink,True);text(f,x,136,desc,11.3,muted)
    z=pane(f,x+23,173,272,272)
    k=row[4:].reshape(-1,2)
    z.set_xlim(-.307,.307);z.set_ylim(-.307,.307);z.set_aspect('equal')
    z.set_xticks([-.25,0,.25],['−0.25','0','0.25']);z.set_yticks([-.25,0,.25],['−0.25','0','0.25'] if not i else [])
    z.tick_params(labelsize=9.5)
    z.add_patch(plt.Circle((0,0),row[0],fc='#d6ecea',ec='#99c4bb',lw=1))
    z.axvline(0,c=light,lw=1);z.axhline(0,c=light,lw=1)
    z.scatter(k[:,0],k[:,1],c=np.where(np.linalg.norm(k,axis=1)<row[0],sea,blue),s=22,lw=0)
    text(f,x+160,479,f"Cutoff {row[0]:.4f}",11,muted,False,'center')
save(f,'Layouts',1.5)
