"""Plot actual predictions and averages with fixed scales."""
from summary import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
ink='#102e45'; muted='#476379';bg='#f3f6f8';teal='#007469';blue='#2a5e97';amber='#a54619'
def page(width,height):
    global f,W,H
    W,H=width,height
    f=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor='white')
def txt(x,y,label,sz=12,c=ink,weight='normal',center=False):
    f.text(x/W,1-y/H,label,ha='center' if center else 'left',va='top',fontsize=sz,color=c,weight=weight)
def rect(x,y,w,h,c):
    f.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,facecolor=c,edgecolor='none',zorder=-1))
def finish(name):
    f.savefig(OUT/(name+'.png'),dpi=100,pad_inches=0)
    plt.close(f)
def show(x,y,n,z,change):
    a=f.add_axes([(x-n/2)/W,1-(y+n)/H,n/W,n/H])
    a.imshow(z,vmin=-.26 if change else .10,vmax=.26 if change else .9,cmap='RdBu_r' if change else 'gray',interpolation='nearest')
    a.set_axis_off()
def example(tag='continuous',prior=False):
    root=OUT/tag if tag=='continuous' else OUT
    table=score[(score.training==tag)&(score.angle==45)&(score.test==('prior' if prior else 'fresh'))].set_index('arm')
    data=np.load(root/'frozen_examples.npz')
    ix=2 if prior else 1
    assert data['index'][ix,0]==(100000 if prior else 510000)
    page(1390,886)
    txt(26,16,'The 45° pattern survives pooling',22,ink,'bold')
    txt(27,61,'The same 97 images are used twice. Only the light assignments change. Each decoder sees one assignment at a time.',13,muted)
    txt(26,233,'Object A',13,ink,'bold')
    txt(26,434,'Object B',13,ink,'bold')
    txt(26,620,'Difference',13,ink,'bold')
    txt(26,648,'A minus B',12,muted)
    txt(26,756,'Error reduction',11.5,ink,'bold')
    txt(26,784,'Correct choice',11.5,ink,'bold')
    rect(0,740,1390,73,bg)
    heads=[('truth','Ground truth','Known objects',ink),('frozen','Frozen model','Original output',amber),('standard','Pooled only','Scale each channel',blue),('white','Pooled only','Whiten channels',teal),('second','Pool + light detail','Add sum of squares',ink)]
    for i,(key,h,sub,c) in enumerate(heads):
        x=276+244*i
        txt(x,101,h,13,c,'bold',True)
        txt(x,126,sub,11.5,muted,center=True)
        z=data['truth'][ix] if key=='truth' else np.load(root/(key+'_examples.npz'))['pred'][ix]
        for j,v in enumerate([z[0],z[1],z[0]-z[1]]):show(x,153+196*j,188,v,j==2)
        for j,metric in enumerate(['skill','choice']):
            text='100%' if key=='truth' else f'{table.loc[key,metric]*100:.2f}%'
            txt(x,754+28*j,text,13,c,'bold',True)
    n='128 prior' if prior else '256 new'
    train='continuous random angles' if tag=='continuous' else '0° and 45°'
    txt(26,825,f'Images show the first test pair and first decoder seed. Scores average {n} pairs across three decoder seeds. Training used {train}.',11.4,muted)
    txt(26,854,'Red means brighter in A. Blue means brighter in B. Error reduction compares the predicted difference with a prediction of zero change.',11.4,muted)
    finish('Prior' if prior else 'Patterns')
def charts():
    page(1450,667)
    txt(26,15,'Which representations preserve fine detail?',21,ink,'bold')
    txt(26,60,'Percent reduction in squared error on the difference between paired images. A model that always returns the same image scores 0%.',12.6,muted)
    cols=[('fresh',0),('fresh',22.5),('fresh',40),('fresh',45),('fresh',50),('disk',45)]
    txt(740,108,'Symmetric light layout',13,ink,'bold',True)
    txt(1327,108,'Random disk',13,ink,'bold',True)
    rect(335,137,790,2,'#c4d4df')
    rect(1225,137,196,2,'#c4d4df')
    for k,(s,a) in enumerate(cols):
        x=415+158*k if k<5 else 1327
        txt(x,148,f'{a}°',12.5,ink,'bold',True)
    arms=['frozen','standard','white','second','cross']
    labels=['Frozen model','Pooled, scaled','Pooled, whitened','Pool + sum of squares','Pool + signed direction']
    def row(tag,j,y):
        txt(26,y+10,labels[j],12.5,teal if j==2 else ink,'bold' if j==2 else 'normal')
        t=score[(score.training==tag)&(score.arm==arms[j])].set_index(['test','angle'])
        for k,key in enumerate(cols):
            x=415+158*k if k<5 else 1327
            v=t.loc[key,'skill']
            mix=max(0,min(1,v))
            fill=np.array([241,244,247])*(1-mix)+np.array([170,217,208])*mix
            rect(x-75,y,150,35,fill/255)
            txt(x,y+8,f'{v:.1%}',12.4,ink,'bold' if j==2 else 'normal',True)
    row('two',0,177)
    for y,tag,title in [(225,'continuous','Probes trained at continuous random angles'),(422,'two','Probes trained at 0° and 45° only')]:
        txt(26,y,title,13,blue,'bold')
        for j in range(1,5):row(tag,j,y+28+38*(j-1))
    txt(26,617,'All probes use the same architecture and three initializations. Only the last two rows in each group use individual light contributions.',11.7,muted)
    txt(26,642,'In the disk test, the objects are identical to the 45° test on the left. The light positions change. No probes were trained on disk pairs.',11.7,muted)
    finish('Transfer')
if __name__=='__main__':
    score=pd.read_csv(OUT/'summary.csv')
    example('two',True)
    if 'continuous' in score.training.unique():
        example()
        charts()
