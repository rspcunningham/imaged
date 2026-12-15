from figures import *
from matplotlib.colors import LinearSegmentedColormap
def draw():
    d=np.load(D/'feedback.npz')
    f=plt.figure(figsize=(1400/96,563/96))
    lab(f,23,17,'July   /   How the camera model gives feedback',ink,17,True)
    lab(f,23,54,'The same microscope equations run on the current reconstruction. Both transformers start with this information.',mute,11)
    signed=LinearSegmentedColormap.from_list('sign',['#1745a4','#6894d2','#f1f3ef','#e79951','#a43712'])
    roi=[crop(d[k],rect) for k in ('amp','prediction','measurement','residual','direction')]
    roi[0]=roi[0]**2/crop(d['amp']**2,white).mean()
    top=np.percentile(np.stack(roi[1:3]),99.5)
    lo=np.percentile(abs(roi[3]),99)
    hi=np.percentile(abs(roi[4]),98)
    for i,(a,title,sub,mx) in enumerate(zip(roi,['CNN estimate','Predicted view','Measured view','Camera error','Image gradient'],['Object intensity','Ring 4, LED 1','Ring 4, LED 1','One exposure','All 97 exposures'],[1.3,top,top,lo,hi])):
        x=23+i*274
        lab(f,x,104,title,color[1] if i==0 else ink,13.2,True)
        lab(f,x,132,sub,mute,10.5)
        ax=pane(f,x,162,256,256*325/240)
        ax.set_axis_off();ax.imshow(a,vmin=0 if i<3 else -mx,vmax=mx,cmap='gray' if i<3 else signed,interpolation='hanning',interpolation_stage='data')
    lab(f,23,527,'Orange shows where the camera saw more light than predicted (fourth panel) and where increasing amplitude would reduce the loss (fifth). Blue indicates the reverse.',mute,10.4)
    save(f,'feedback',192)
if __name__=='__main__':draw()
