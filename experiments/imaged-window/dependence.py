from figures import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
keys=MODELS+['cnn']
f=fig(1395,687)
lab(f,24,13,'Which input shifts change the recovered bars?',ink,17.2,True)
lab(f,24,53,'Each square shows how much the two finest triplets changed after registration, relative to the unshifted result. Darker means a larger change.',mute,11.1)
norm=Normalize(0,.35)
cmap=LinearSegmentedColormap.from_list('blues',['#f1f6f9','#9bbfda','#346ba4','#0c2b52'])
for j,case in enumerate(['syn','july']):
    for i,k in enumerate(keys):
        x=103+i*215;y=152+j*224
        s=pd.read_csv(D/k/(case+'_shifts.csv')).iloc[:64]
        if not j:lab(f,x,101,NAMES[k],colors[k],12.5,True)
        a=pane(f,x,y,170,170)
        mat=s.change_intensity.to_numpy().reshape(8,8)
        a.imshow(mat,norm=norm,cmap=cmap,interpolation='nearest',origin='upper')
        a.set_xticks(range(8));a.set_yticks(range(8))
        a.tick_params(labeltop=True,labelbottom=False,labelleft=i==0,labelsize=9,pad=2)
        a.set_xticks(np.arange(-.5,8,1),minor=True);a.set_yticks(np.arange(-.5,8,1),minor=True)
        a.tick_params(which='minor',length=0);a.grid(which='minor',color='white',lw=.6)
        if not i:a.set_ylabel('Synthetic' if not j else 'July',fontsize=13.3,color=ink,weight='bold',labelpad=12)
        lab(f,x+85,y+176,f'Max  {mat.max():.1%}',colors[k],10.8,True,'center')
a=pane(f,105,614,377,12)
f.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=a,orientation='horizontal',format=PercentFormatter(1,0))
lab(f,548,604,'Across = shift right. Down = shift down. Each step is one camera pixel.',mute,10.8)
lab(f,548,635,'The colour scale measures RMS intensity difference as a fraction of white.',mute,10.8)
save(f,'grid',192)
