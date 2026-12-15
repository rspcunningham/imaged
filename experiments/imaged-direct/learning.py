"""Training and generalization on the pre-existing simulation test split."""
from figures import *

f=fig(1236,500)
lab(f,24,14,'Learning from the same examples',ink,17,True)
lab(f,24,50,'Error is the root mean square difference in object amplitude. Both models use the same 100,000 crops in the same order.',mute,11)
a=pane(f,87,139,479,252)
a.grid(axis='y',color=grid)
a.set_title('Training   /   Central crop',fontsize=12.6,weight='bold',pad=13)
frames=[pd.read_csv(P/'imaged-inverse-large/large_long.csv'),pd.read_csv(D/'direct.csv')]
assert np.array_equal(frames[0].scenes_seen,frames[1].scenes_seen)
for t,k in zip(frames,['cnn','transformer']):
    assert t.step.iloc[-1]==10000
    a.plot(t.step,t.loss_rmse,color=colors[k],lw=1.0,alpha=.25)
    # Non-overlapping groups of five consecutive log points, 500 updates each.
    rmse=np.sqrt(np.mean(t.loss_rmse.to_numpy().reshape(-1,5)**2,axis=1))
    a.plot(t.step[4::5],rmse,color=colors[k],label=titles[k],lw=2.1)
a.set_ylabel('Amplitude RMSE');a.set_xlabel('Training updates')
a.set_ylim(.04,.12)
a.set_xticks(np.arange(0,10001,2000),['0','2,000','4,000','6,000','8,000','10,000'])
a.legend(frameon=False,loc='upper right')
t=pd.read_csv(D/'independent.csv')
b=pane(f,690,139,478,252)
b.grid(color=grid)
b.set_title('64 additional synthetic scenes   /   Whole image',weight='bold',fontsize=12.6,pad=13)
q=t.pivot(index='scene',columns='method',values='rmse')
lim=np.ceil(q.to_numpy().max()*100)/100+.005
b.plot([0,lim],[0,lim],ls='--',color=mute,lw=1.25,zorder=-1)
for c,win in [('cnn',q.cnn<q.transformer),('transformer',q.transformer<q.cnn)]:
    u=q[win]
    b.scatter(u.cnn,u.transformer,s=33,color=colors[c],alpha=.78,label=f'{titles[c]} lower on {len(u)}')
b.set_xlim(0,lim);b.set_ylim(0,lim)
b.set_xlabel('CNN error');b.set_ylabel('Transformer error')
b.legend(frameon=False,loc='upper left')
lab(f,24,462,'Left, faint lines show 100-update results and solid lines show 500-update averages. Right, the diagonal marks equal error.',mute,10.5)
save(f,'learning',192)
