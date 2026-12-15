from style import *
sys.path.insert(0,str(BASE/'imaged-window'))
from diversity import generate
def show():
    s=np.load((DIR/'reference' if (DIR/'reference').exists() else BASE/'imaged-local-views')/'prior/setups.npy')
    f=make(1410,955)
    text(f,24,14,'What varied across the six runs?',19.7,ink,True)
    text(f,24,58,'Each object appears under all three layouts. Every layout includes the centre light and 96 other directions.',12.2,muted)
    for i,k in enumerate(layouts(s[0,4:].reshape(-1,2),0)):
        x=31+i*453
        text(f,x+209,109,['A / D     Rings','B / E     Random angles','C / F     Random disk'][i],13.5,ink,True,ha='center')
        a=pane(f,x+76,146,266,266)
        a.set_aspect('equal');a.set_axis_off();a.set_xlim(-.247,.247);a.set_ylim(-.247,.247)
        for r in [.1,.2]:a.add_patch(plt.Circle((0,0),r,color='#b2c6d6',lw=1,ls=':',fill=False))
        a.scatter(*k.T,color=blue,s=27,ec='white',lw=.55)
        text(f,x+209,422,['Rotate and perturb the original array','Keep each radius and redraw its angle','Sample freely across the disk'][i],11.6,muted,ha='center')
    rule(f,24,469,1362,1)
    for i in range(5):
        a,p=generate(i)
        af,pf,fill=enrich(a,p,i)
        for j,b in enumerate([a,af]):
            panel(f,191+234*i,505+201*j,188,b[177:385,177:385],.78)
    for y,b,sb,c in [(554,'A   B   C','Original',blue),(754,'D   E   F','Enriched',teal)]:
        text(f,26,y,b,15.5,c,True);text(f,26,y+32,sb,12.5,ink,True);text(f,26,y+57,'objects',12.5,muted)
    text(f,24,917,'The lower row adds fine strokes, curves, repeated lines, crossings and dots to the same scenes. These are the central regions of training scenes 1–5.',11.2,muted)
    export(f,'Training')
if __name__=='__main__':show()
