"""All six models against each held-out layout and angle in one figure."""
from figures import *
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
def grid():
    f=make(1430,909)
    text(f,24,15,'How well does each model transfer?',19.5,ink,True)
    text(f,24,56,'Rows are tests and columns are training conditions. Compare A with D, B with E, and C with F. Each column uses the same final weights throughout.',11.5,muted)
    w=182;x0=290
    for j,key in enumerate(ARMS):header(f,x0+j*w,109,key,fs=11.6)
    d=read('summary').set_index(['layout','model'])
    p=read('rotation_summary').set_index(['angle','model'])
    def cell(x,y,w,h,a,color,high,txt):
        rgb=np.array(to_rgb(color))
        bg=rgb*a+(1-a)*np.ones(3)
        f.add_artist(Rectangle((x/1430,1-(y+h)/909),w/1430,h/909,transform=f.transFigure,facecolor=bg))
        text(f,x+w/2,y+13,txt,13.1,ink,high,ha='center')
    for b,(layout,title,metric) in enumerate([(['rings','angles','disk','spiral'],'Finest bars   /   Intensity RMSE, lower is better','finest_intensity_rmse'),([0,22.5,45,90],'Paired images   /   Recovered change, ideal 100%','gain')]):
        data=d if b==0 else p
        y=175+b*324
        text(f,24,y,title,14.2,ink,True)
        matrix=np.array([[data.loc[(l,key),metric] for key in ARMS] for l in layout])
        for j,l in enumerate(layout):
            pos=y+47+59*j
            lab=['Rings    ·    24 setups','Angles   ·    12 setups','Disk       ·    12 setups','Spiral    ·    8 setups'][j] if b==0 else f'{l}°     ·    128 pairs'
            text(f,24,pos+14,lab,12.35,muted,True)
            for k,v in enumerate(matrix[j]):
                x=x0+k*w
                a=.07+.29*((matrix.max()-v)/(np.ptp(matrix)+1.e-12)) if not b else .045
                txt=f'{v:.4f}' if not b else f'{100*v:+.3f}%'
                cell(x,pos,w-6,53,a,teal if not b else blue,not b and v==matrix[j].min(),txt)
    text(f,24,842,'Bold values mark the lowest mean bar error in each row. A model that always returns the same output for both members of a pair recovers 0%.',11.4,muted)
    text(f,24,868,'The rotation tests reuse the same 128 pairs. The two random-layout tests share the first 12 ring setups’ lens settings.',11.4,muted)
    export(f,'Transfer')
if __name__=='__main__':grid()
