from design import *
from paper import make, text, pane, rule, panel, matplotlib, plt, ink,muted,gray,orange,teal,blue,effects
COLORS={'G':muted,**dict(zip(ARMS,['#245995','#2766ab','#275594','#007068','#007468','#007268']))}
LABEL=dict(zip(ARMS,['Rings','Angles','Disk','Rings + fine','Angles + fine','Disk + fine']))
def header(f,x,y,a,ref='Ground truth',fs=13.4):
    col=COLORS[a]
    rule(f,x,y+1,5,19,col)
    text(f,x+12,y,ref if a=='G' else a+'   '+LABEL[a],fs,col,True)
def export(f,name,big=1):
    f.savefig(RES/(name+'.png'),dpi=96)
    if big>1:f.savefig(RES/(name+'-full.png'),dpi=big*96)
    plt.close(f)
