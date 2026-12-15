"""Read the 97 exposures in their true channel order. Show five spatial tokens."""
from figures import *
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
import json
names=json.loads((DEMO/'split.json').read_text())['fit']
v=np.load(J/'observations.npy',mmap_mode='r')
f=fig(1284,811)
ax=pane(f,0,0,1284,811);ax.set_xlim(0,1284);ax.set_ylim(811,0);ax.axis('off')
def box(x,y,w,h,fc,ec='none',r=5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor=ec,lw=1.4))
def arrow(x,y,xx,yy):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=14,color=mute,lw=1.5))
lab(f,25,17,'From 97 camera images to a sequence of pixel tokens',ink,18,True)
lab(f,25,55,'July   /   Five adjacent camera pixels from row 242. Each pixel becomes one token. Each LED always fills the same slot.',mute,11.8)
green='#00695e'
lab(f,24,107,'One pixel in four of the 97 views',ink,13,True)
for j,k in enumerate([0,7,16,96]):
    x,y=25+183*(j%2),147+242*(j//2)
    a=crop(v[k],rect)
    title='Centre' if k==0 else 'LED '+names[k][4:9]
    lab(f,x,y,f'{k+1}   '+title,ink,11.1,True)
    show(f,x,y+25,150,203.125,a,float(np.quantile(a,.996)),False,'bilinear')
    u=158-56;w=242-18
    t=f.axes[-1]
    t.plot(u+.5,w+.5,'o',mfc='none',mew=2.5,mec='#132942',ms=13)
    t.plot(u+.5,w+.5,'o',mfc='none',mew=1.5,mec='#ffcc4a',ms=13)
    t.plot(u+.5,w+.5,'o',mfc='#ffcc4a',mec='#17354b',mew=.6,ms=4)
lab(f,24,648,'Gold circles mark pixel (158, 242).',ink,11,True)
lab(f,24,673,'Brightness is scaled per thumbnail.',mute,10.8)
lab(f,410,107,'Sequence order',ink,13,True)
arrow(590,118,1246,118)
lab(f,410,164,'LLM',ink,13,True)
lab(f,410,193,'Text tokens',mute,10.8)
lab(f,410,254,'Imaging',ink,13,True)
lab(f,410,283,'Pixel tokens',mute,10.8)
lab(f,410,342,'Slot       LED',mute,11.3,True)
for j,k in enumerate([0,1,7,16,34,61,96]):
    y=382+j*41
    lab(f,410,y+3,str(k+1),ink,11.5,True)
    lab(f,470,y+3,'Centre' if k==0 else names[k][4:9],mute,11.5)
for i,word in enumerate(['The','light','hits','the','chart']):
    x=574+i*138;hi=i==2; c=green if hi else ink
    box(x,150,125,66,'#e7eff5')
    lab(f,x+62.5,168,word,ink,14,True,'center')
    box(x,242,125,419,'#dbf3e8' if hi else '#f0f5f8',green if hi else 'none',7)
    lab(f,x+62.5,259,f'({156+i}, 242)',c,11.85,True,'center')
    lab(f,x+62.5,287,'97 values',c if hi else mute,10.5,False,'center')
    lab(f,x+62.5,339,'↓',c,14,True,'center')
    for j,k in enumerate([0,1,7,16,34,61,96]):
        y=382+41*j
        lab(f,x+62.5,y+3,f'{float(v[k,242,156+i]):.4f}',c,12,hi,'center')
    lab(f,x+62.5,670,'One token' if hi else '',green,11.7,True,'center')
box(21,717,1237,72,'#f0f5f8')
lab(f,38,729,'Read down for different lights at one pixel. Read across for the same light at neighboring pixels.',ink,12.5,True)
lab(f,38,761,'Seven of 97 slots shown before normalization. The full July field has 360 × 360 = 129,600 pixel tokens, arranged on a 2D grid.',mute,11)
save(f,'tokens',192)
