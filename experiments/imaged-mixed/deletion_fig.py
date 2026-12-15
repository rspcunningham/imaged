from figures import *
v=read('deletions'); v['layout']=np.where(v.seed<900000,'rings','spirals')
v['negative']=(v.delta<0).astype(int)
q=v.groupby(['layout','axis','model']).agg(brightening=('delta','mean'),reversals=('negative','sum'),n=('seed','count'))
q.to_csv(RES/'axis_summary.csv')
print(q)
z=np.load(RES/'deleted_images.npz')
f=make(1470,865)
text(f,24,14,'What happens when we remove the middle stripe?',18.6,ink,True)
text(f,24,54,'Each time we erase a stripe in the object and simulate all 97 images again. The centre should go from black to white, a change of +100%.',11.6,muted)
for i,key in enumerate(arms):
    x=170+i*258
    heading(f,x,103,key,fs=12.2)
    for j,ax in enumerate('XY'):
        y=151+j*331
        im=(z[ax+key]/.55)**2
        for k in [0,1]:
            panel(f,x+k*122,y,118,im[k],1.70)
            text(f,x+k*122+59,y+127,['Before','After'][k],10.8,muted,ha='center')
        panel(f,x+61,y+160,118,im[1]-im[0],1,-1,cmap='RdBu_r')
        val=100 if i==0 else 100*q.loc[('rings',ax,key),'brightening']
        text(f,x+120,y+289,f'{val:+.1f}%  mean change',11.5,ink if val>0 else orange,True,ha='center')
for j,name in enumerate(['Vertical','Horizontal']):
    y=151+j*331
    text(f,24,y+38,name,13.3,ink,True)
    text(f,24,y+65,'Group 9.3',11.7,muted)
    text(f,24,y+194,'After',11.6,ink,True)
    text(f,24,y+218,'− Before',11.6,ink,True)
rule(f,24,471,1418,1)
text(f,24,825,'Images show ring setup 01. Scores average all 24 ring setups at the erased stripe. Red means brighter, blue means darker, and white means unchanged.',10.9,muted)
export(f,'Deletion')
