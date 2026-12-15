"""Concept diagram only, separate from the four models that were evaluated."""
from figures import *
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
W,H=1512,672
f=make(W,H)
def box(x,y,w,h,name,desc,c,fc):
    f.add_artist(FancyBboxPatch((x/W,1-(y+h)/H),w/W,h/H,boxstyle='round,pad=0,rounding_size=.009',
        transform=f.transFigure,facecolor=fc,edgecolor=c,linewidth=1.2,mutation_aspect=W/H))
    text(f,x+w/2,y+18,name,12.8,c,True,ha='center')
    text(f,x+w/2,y+50,desc,11.4,ink,ha='center')
def line(x,y,xx,yy,c,arrow=True):
    f.add_artist(FancyArrowPatch((x/W,1-y/H),(xx/W,1-yy/H),transform=f.transFigure,arrowstyle='-|>' if arrow else '-',
        mutation_scale=13,shrinkA=0,shrinkB=0,color=c,linewidth=1.6))
def join(x,y,t,u,c,m):
    line(x,y,m,y,c,False);line(m,y,m,u,c,False);line(m,u,t,u,c)
text(f,28,17,'One set of captures, two ways to predict a missing view',19,ink,True)
text(f,28,60,'Proposed experiment   /   The encoder sees the available images. Only the loss sees the two withheld images.',12.4,muted)
text(f,28,119,'01    Encode the available views once',13.1,ink,True)
text(f,780,119,'02    Compare two decoders',13.1,ink,True)
text(f,1220,119,'03    Score both queries',13.1,ink,True)
b='#eff6fc';g='#eaf7f4';s='#f3f6f8'
box(28,183,305,92,'95 observed views','Image patches + light settings',muted,s)
box(389,183,287,92,'Shared set encoder','Spatial features of this sample',muted,s)
line(333,229,389,229,muted)
box(780,183,368,92,'A    Learned view decoder','Predict intensity from features + query',blue,b)
line(676,229,780,229,blue)
box(780,330,368,92,'B    Shared object + simulator','Recover amplitude and phase, then render',teal,g)
join(676,229,780,376,teal,711)
box(28,330,305,92,'Two requests','Light direction, pupil, pixel size',muted,s)
line(333,406,780,406,muted)
# Separate query input into both competing decoders.
line(752,406,752,250,muted,False);line(752,250,780,250,muted)
box(1220,183,264,92,'Predicted images','View 1 and view 2',blue,b)
box(1220,330,264,92,'Predicted images','View 1 and view 2',teal,g)
line(1148,229,1220,229,blue);line(1148,376,1220,376,teal)
rule(f,28,468,1456,1)
text(f,28,499,'Training on real measurements',13.3,ink,True)
text(f,28,534,'Compare each prediction to its withheld capture.',12,muted)
text(f,28,561,'Also compare the predicted and measured change between views.',12,muted)
text(f,780,499,'Training on simulated measurements',13.3,ink,True)
text(f,780,534,'Add queries for larger apertures and finer detector grids.',12,muted)
text(f,780,561,'Check the object and the wide-aperture image separately.',12,muted)
text(f,28,619,'At inference, reuse the scene representation for any supported query. No image from a requested view is needed.',12.1,teal,True)
export(f,'Proposal')
