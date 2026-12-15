"""Compare the same July bars when the origin of the input grid changes."""
from figures import *
tab=pd.read_csv(D/'july_grid.csv')
f=fig(1170,595)
lab(f,22,14,'The same July measurements, shifted by whole pixels',ink,17,True)
lab(f,22,53,'The inputs move together. After reconstruction the exact shift is undone, so every crop shows the same physical area.',mute,11)
lab(f,22,101,'Finest bars',ink,13,True)
lab(f,22,130,'Group 9.3',mute,11)
for j,(x,y) in enumerate([(0,0),(1,0),(0,1),(1,1)]):
    col=160+j*248
    lab(f,col,101,['Original origin','Right one pixel','Down one pixel','Right and down'][j],ink,12.6,True)
    for i,k in enumerate(['cnn','transformer']):
        data=np.load(D/f'{k}.shifts.npy',mmap_mode='r')
        ref=crop(np.load(D/f'july_{k}.npy').astype(float)**2,white).mean()
        r=data[y*8+x, (309-76)*4-860:(327-76)*4-860,(546-396)*4-220:(576-396)*4-220].astype(float)**2/ref
        s=tab[(tab.method==k)&(tab.dx==x)&(tab.dy==y)].iloc[0].bf_modulation
        yy=144+199*i
        if j==0:lab(f,22,yy+56,titles[k],colors[k],12.5,True)
        show(f,col,yy,230,138,r,1.7,False,'nearest')
        lab(f,col+115,yy+148,f'{s:.3f}',colors[k],12.5,True,'center')
lab(f,22,549,'Values measure stripe strength at the expected spacing. Across all 64 shifts, the CNN stayed at 0.400 and the transformer ranged from 0.056 to 0.213.',mute,10.4)
save(f,'July-grid',192)
