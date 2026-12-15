"""Compare one-pass models without mixing in any of the iterative CNN refiners."""
from figures import *
from matplotlib.patches import Rectangle, Circle
import sys
early='--early' in sys.argv
order=['cnn','pixel','slide','both','base','wide']
titles=['CNN','Pixel transformer','Sliding · 64','Sliding · 388','Windowed · 64','Windowed · 388']
left=['1 pixel  ·  97 → 48','1 pixel  ·  97','2×2 pixels  ·  388 → 64','2×2 pixels  ·  388','2×2 pixels  ·  388 → 64','2×2 pixels  ·  388']
right=['6 layers of 3×3 filters','2 sliding 7×7 blocks','2 sliding 4×4 blocks','2 sliding 4×4 blocks','2 tiled 4×4 blocks','2 tiled 4×4 blocks']
params=['116k','199k','113k','3.06M','113k','3.06M']
data=pd.read_csv(D/('progress.csv' if early else 'summary.csv')).set_index(['model','chart'])
def glyph(x,y,k):
    ax=pane(f,x,y,57,57)
    ax.set_xlim(0,8);ax.set_ylim(8,0);ax.axis('off')
    color=colors[k]
    x0,x1,y0,y1={'base':(0,4,0,4),'wide':(0,4,0,4),'both':(2,6,2,6),'slide':(2,6,2,6),'pixel':(0,7,0,7),'cnn':(2,5,2,5)}[k]
    for i in range(8):
        for j in range(8):
            yes=x0<=i<x1 and y0<=j<y1
            ax.add_patch(Rectangle((i,j),1,1,facecolor=color if yes else '#e1e9ef',ec='white',lw=.48))
    if k in ['wide','base']:
        ax.plot([4,4],[0,8],color=ink,lw=.94)
        ax.plot([0,8],[4,4],color=ink,lw=.94)
    ax.add_patch(Circle((3.5,3.5),.49,ec='white',fc='#ffb93c',lw=.75))
def rule(x,y,w,h,c):
    ax=pane(f,x,y,w,h);ax.axis('off');ax.add_patch(Rectangle((0,0),1,1,color=c))
f=fig(1344,865)
lab(f,23,15,'One-pass reconstruction   /   What each model sees and recovers',ink,17.3,True)
lab(f,23,51,'97 exposures   ·   Ring 3 excluded   ·   2,048 synthetic scenes   ·   10,000 updates   ·   No retraining on July',mute,11.6)
for x,w,s in [(22,494,'Architecture'),(532,312,'Synthetic   /   Known truth'),(865,456,'July   /   Real measurements')]:
    lab(f,x,97,s,ink,13.5,True);rule(x,126,w,1.8,'#91adc1')
for x,h in [(22,'Layer 1'),(97,'Model   /   Input'),(321,'Spatial mixing'),(532,'Finest bars'),(689,'Error ↓'),(770,'Halo ↓'),(865,'Finest bars'),(1018,'Shift ↓'),(1108,'Stripe strength'),(1253,'Rim')]:
    lab(f,x,138,h,mute,10.9,True)
for i,k in enumerate(order):
    y=169+i*88
    if i%2==0:rule(15,y,1314,87,'#f4f8fa')
    glyph(23,y+15,k)
    lab(f,97,y+17,titles[i],colors[k],13.4,True)
    lab(f,97,y+47,left[i],mute,10.6)
    lab(f,321,y+17,right[i],ink,11.5,True)
    lab(f,321,y+47,params[i]+' parameters',mute,10.5)
    if early and k=='both':
        lab(f,532,y+32,'Training in progress',mute,12,True)
        continue
    s=data.loc[k,'syn'];j=data.loc[k,'july']
    a=np.load(D/k/'syn_crops.npy')[0].astype(float)**2/.55**2
    b=np.load(D/k/'july_crops.npy')[0].astype(float)**2/float((D/k/'white.txt').read_text())
    show(f,532,y+12,128,64,np.hstack(a),1.7,False,'nearest')
    show(f,865,y+8,120,72,b,1.7,False,'nearest')
    for x,val in [(689,f'{s.score_mean:.3f}'),(770,f'{s.halo_mean:.1f}%'),(1018,f'{j.rms_shift:.1%}'),(1108,f'{j.score_mean:.3f}'),(1253,f'{j.halo_mean:.1f}%')]:
        lab(f,x,y+32,val,ink,12.7,True)
rule(22,707,1297,1.5,'#91adc1')
lab(f,23,722,'Global transformer  /  Untested',ink,12.8,True)
lab(f,376,723,'Every spatial token could attend to the entire image. All transformers above use local attention.',mute,11.2)
lab(f,23,764,'Each grid shows one layer’s neighborhood in tokens. The dot is the output location. Tiled attention shifts its grid in the second layer.',mute,10.9)
lab(f,23,793,'Crops show the original position. Scores use all 64 positions. Error is fine-bar intensity RMSE. Shift is variation after undoing each input shift.',mute,10.9)
lab(f,23,822,'Halo and rim measure excess edge brightness. Stripe strength measures contrast at the expected spacing. Bent or misplaced bars can still score highly.',mute,10.8)
save(f,'interim' if early else 'overview',192)
