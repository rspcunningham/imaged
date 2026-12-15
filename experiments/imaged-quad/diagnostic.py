from quadplots import *
from pairs import setup_pair
def render():
    df=read('stage_summary').set_index(['model','stage'])
    p=read('primary_summary').set_index(['model','angle'])
    knock=read('intervention_summary').set_index(['arm','angle','mode'])
    a=np.pi/4
    rot=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    for seed in range(100000,100128):
        k=setup_pair(seed)['k']
        def dist(v):
            old,new=v.astype('f')/144
            return np.linalg.norm(old-new,axis=-1)
        assert abs(dist(k)-dist(k@rot)).max()<1e-7
    f=make(1488,660)
    text(f,28,15,'The model uses the sign, but its effect stays small',20.5,ink,True)
    text(f,28,62,'Both models trained on the same 4,096 randomly rotated symmetric pairs. These tests use 128 held-out pairs.',12.2,muted)
    rule(f,28,105,1432,1)
    text(f,28,130,'How much do the two inputs differ at each stage?',14.4,ink,True)
    text(f,28,169,'RMS difference at 45° as a percentage of the difference at 0°',11.6,muted)
    text(f,365,217,'Original',11.5,blue,True,ha='center')
    text(f,572,217,'With quadratic features',11.5,teal,True,ha='center')
    for j,(k,title) in enumerate([('raw','Light coordinates'),('coordinates','Encoded coordinates'),('pooled','After pooling lights'),('block1','Spatial block 1'),('block2','Spatial block 2'),('output','Reconstructed image')]):
        y=252+45*j
        text(f,31,y+6,title,11.7,ink,j==2)
        for arm,x,col in [('T',365,blue),('Q',572,teal)]:
            v=1 if k=='raw' else float(df.loc[(arm,k),'ratio'])
            rule(f,x-95,y,190,36,matplotlib.colors.to_rgba(col,.08+.22*v**.5))
            text(f,x,y+6,('100%' if k=='raw' else f'{100*v:.1f}%'),12.1,col,True,ha='center')
    rule(f,726,126,1,416)
    text(f,773,130,'What happens if we change only 2xy?',14.4,ink,True)
    text(f,773,169,'Recovered change at 45°  /  ideal 100%  /  signed model',11.6,muted)
    ax=pane(f,962,239,468,245)
    vals=np.array([p.loc[('Q',45),'gain'],knock.loc[('Q',45,'cross'),'gain'],knock.loc[('Q',45,'invert'),'gain']])*100
    ax.axvline(0,c='#9eb1c2',lw=1.1)
    ax.barh([2,1,0],vals,height=.52,color=[teal,muted,orange])
    ax.set_yticks([2,1,0],['As trained','Set 2xy to zero','Reverse its sign'],fontsize=11.9,color=ink)
    ax.tick_params(axis='y',pad=14)
    ax.set_xticks([])
    ax.set_xlim(-.26,.45)
    for j,v in enumerate(vals):
        ax.text(v+.014*np.sign(v),2-j,f'{v:+.3f}%',fontsize=11.8,va='center',ha='left' if v>0 else 'right',color=ink,fontweight='bold')
    text(f,28,563,'Left measures the size of any response. Right measures how much of that response matches the correct image change.',12.2,ink,True)
    text(f,28,607,'The layer comparison is descriptive. It cannot determine how much information is still decodable at each stage or locate a unique cause.',11.9,muted)
    save(f,'Inside')
if __name__=='__main__':render()
