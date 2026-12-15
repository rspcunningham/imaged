from figures import *
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
w=np.load(D/'position_table.npy')
r=(np.arange(7)-3)/2.
initial=-np.linspace(.2,1.4,8)[:,None,None]*(r[:,None]**2+r[None,:]**2)
cmap=LinearSegmentedColormap.from_list('bias',['#162b45','#235a72','#2b9399','#8ad7bd','#ffed96'])
f=fig(1280,675)
lab(f,23,15,'Where the pixel transformer prefers to look',ink,17.7,True)
lab(f,23,53,'Each square shows a learned preference for one relative position, before accounting for the image. The outline marks the centre pixel.',mute,11.2)
for j,layer in enumerate([initial,w[0],w[1]]):
    y=134+j*152
    lab(f,22,y+40,['Initial','Layer 1','Layer 2'][j],ink,13.6,True)
    lab(f,22,y+66,'Both layers' if j==0 else 'Trained',mute,10.6)
    for i,b in enumerate(layer):
        x=131+i*142
        if j==0:lab(f,x+61,99,'Head '+str(i+1),ink,12,True,'center')
        a=pane(f,x,y,122,122)
        a.imshow(np.exp(b-b.max()),cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
        a.set_xticks(np.arange(.5,6,1));a.set_yticks(np.arange(.5,6,1));a.grid(color='white',lw=.55,alpha=.25)
        a.set_xticklabels([]);a.set_yticklabels([])
        a.add_patch(Rectangle((2.52,2.52),.96,.96,lw=1.4,ec='white',fc='none'))
        a.add_patch(Rectangle((2.62,2.62),.76,.76,lw=1,ec='#1d334d',fc='none'))
bar=pane(f,131,597,301,13)
f.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cmap),cax=bar,orientation='horizontal',ticks=[0,.25,.5,.75,1])
lab(f,477,586,'Yellow marks the strongest positional preference within a head.',ink,11.7,True)
lab(f,477,616,'Scale shows relative weight if the image gives all 49 positions equal scores.',mute,10.8)
save(f,'positions',192)
