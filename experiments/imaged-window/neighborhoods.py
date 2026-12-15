"""Show exactly which keys two adjacent queries use in the first block."""
from figures import *
from matplotlib.patches import Rectangle,Circle
f=fig(1136,574)
lab(f,24,15,'What changes when the query moves one token to the right?',ink,17,True)
lab(f,24,52,'First attention layer   /   Each square is one 2×2 patch of camera pixels. The dot marks the token being updated.',mute,11.1)
for i,slide in enumerate([False,True]):
    x=24+556*i
    hue='#106d64' if slide else '#355f88'
    lab(f,x,101,'Sliding attention' if slide else 'Windowed attention',hue,14.5,True)
    lab(f,x,132,'The neighborhood follows the dot.' if slide else 'The dot crosses the fixed tile boundary.',mute,11.6)
    for q in range(2):
        a=pane(f,x+q*270,183,250,187.5)
        a.set_xlim(0,8);a.set_ylim(6,0);a.axis('off')
        start=(2+q) if slide else (4*q)
        for r in range(6):
            for col in range(8):
                on=1<=r<5 and start<=col<start+4
                a.add_patch(Rectangle((col,r),1,1,facecolor=hue if on else '#ecf1f5',edgecolor='white',linewidth=1.4))
        if not slide:a.plot([4,4],[0,6],c='#7b91a2',lw=1.2,ls=(0,(2,2)))
        a.add_patch(Circle((3.5+q,2.5),.255,fc='#ffba4e',ec='white',lw=1.3))
        lab(f,x+q*270+125,383,'One token right' if q else 'Starting token',mute,11.4,False,'center')
    lab(f,x,433,'12 of 16 tokens stay in view' if slide else '0 of 16 tokens stay in view',hue,14.6,True)
    lab(f,x,469,'One column leaves and one enters.' if slide else 'Inside a tile all 16 would stay in view.',mute,11.5)
lab(f,24,524,'Layer two shifts the window grid by two tokens. Sliding attention continues to use a neighborhood relative to each query.',mute,11.1)
save(f,'neighborhoods',192)
