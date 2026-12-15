from figures import *
def deletion_plot():
    f=make(1540,738)
    text(f,24,13,'Would the model notice a missing stripe?',18,ink,True)
    text(f,24,52,'Each pair shows the same setup before and after the middle stripe was removed from the object and all 97 measurements were regenerated.',11.3,muted)
    for i,key in enumerate(['truth']+MODELS):
        x=154+i*230
        text(f,x,97,names[key] if i else 'Ground truth',12.3,colors[key] if i else muted,True)
        for j,tag in enumerate(['present','removed']):text(f,x+j*110,125,['Present','Removed'][j],10.4,muted)
        for r,(seed,ax) in enumerate([(592300,'X'),(592300,'Y'),(923900,'X'),(923900,'Y')]):
            with np.load(O/f'drop_{seed}_{ax}.npz') as arr:
                for j,tag in enumerate(['present','removed']):
                    img=(arr[key+'_'+tag].astype(float)/.55)**2
                    show(f,x+j*110,152+119*r,104,img,1.7,False,'nearest')
    for r,(layout,axis) in enumerate([('Rings 01','Vertical'),('Rings 01','Horizontal'),('Spiral 01','Vertical'),('Spiral 01','Horizontal')]):
        text(f,24,182+119*r,layout,11.9,ink,True);text(f,24,206+119*r,axis,10.8,muted)
    rectbox(f,24,380,1490,1,light)
    text(f,24,641,'Mean reconstructed centre intensity across all 24 ring setups, both orientations, relative to clear white',11,muted,True)
    table=pd.read_csv(O/'summary.csv')
    q=table[table.layout=='rings'].set_index('model')
    for i,key in enumerate(['ref']+MODELS):
        s='0% → 100%' if key=='ref' else f"{q.loc[key,'before']:.1%} → {q.loc[key,'removed']:.1%}"
        text(f,154+i*230+106,678,s,12.4,colors[key],True,'center')
    save(f,'Deletion')
def paired():
    f=make(1480,636)
    text(f,24,13,'Spatial context before pooling  /  Same data, 32 extra weights',18,ink,True)
    text(f,24,53,'One point per synthetic setup. Below the diagonal, 3×3 has less error. Above it, the pointwise control has less error.',11.6,muted)
    d=DATA[DATA.case!='nominal'].copy();d['rim_abs']=d.halo_percent.abs()
    d['error']=d.finest_intensity_rmse
    t=pd.read_csv(O/'deletion.csv');t['response']=(t.delta-1).abs()
    for idx,(label,col) in enumerate([('Finest bars','error'),('Plain-edge rim','rim_abs'),('Response to stripe deletion','response')]):
        p=(t if idx==2 else d).pivot_table(index='seed',columns='model',values=col)
        x=57+idx*484
        text(f,x+25,111,label,13,ink,True)
        ax=pane(f,x+36,161,331,331)
        xyv=p[['point','local']].to_numpy();upper=xyv.max();lower=xyv.min()
        padding=(upper-lower)*.10;l=max(0,lower-padding);r=upper+padding
        ax.set_xlim(l,r);ax.set_ylim(l,r);ax.grid(c=light)
        ax.plot([l,r],[l,r],c='#8aa3b2',ls='--')
        for name,which,color in [('Rings',p.index<900000,blue),('Spiral',p.index>=900000,rust)]:
            q=p[which]
            ax.scatter(q.point,q.local,color=color,s=42,alpha=.85,ec='white',lw=.7,zorder=4)
            text(f,x+35+(0 if name=='Rings' else 174),554,name+'   '+str(int((q.local<q.point).sum()))+'/'+str(len(q)),11.3,color,True)
        ax.set_xlabel('1×1 control',labelpad=8);ax.set_ylabel('3×3 per capture',labelpad=9)
        step=mpl.ticker.MaxNLocator(5)
        ax.xaxis.set_major_locator(step);ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        if idx==1:
            ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,decimals=0));ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,decimals=0))
    text(f,24,598,'Counts show setups where 3×3 has lower error. Left to right, scores measure group 9.3 intensity RMSE, absolute rim height, and deviation from the ideal intensity change of 1.',10.7,muted)
    save(f,'Paired')
def direction():
    f=make(1476,519)
    text(f,25,14,'Do the models use direction?',18,ink,True)
    text(f,25,52,'The image stack never changes. Only the supplied directions change, preserving the radial distance of every light. Lower fine-bar error is better.',11.3,muted)
    t=pd.read_csv(O/'sensitivity.csv')
    rectbox(f,742,100,1,338,light)
    for i,layout in enumerate(['rings','spiral']):
        x=25+739*i
        text(f,x,100,['24 perturbed ring setups','8 new spiral layouts'][i],14,ink,True)
        sub=t[t.layout==layout].pivot(index='model',columns='probe',values='rmse')
        for j,name in enumerate(['Correct','Shuffled','Rotated 90°']):
            text(f,x+280+j*152,149,name,11.4,muted,True,'center')
        for a,name in enumerate(NEW):
            y=192+a*75
            text(f,x,y+8,names[name],11.5,colors[name],True)
            for j,test in enumerate(['correct','wrong_angle','rotate90']):
                val=sub.loc[name,test]; delta=val-sub.loc[name,'correct'];px=x+280+152*j
                rectbox(f,px-66,y-5,132,57,'#e4f3ee' if not j else '#eff4f6')
                text(f,px,y,f'{val:.4f}',13.5,colors[name],True,'center')
                text(f,px,y+26,'Reference' if not j else f'{delta:+.4f}',10.1,muted,False,'center')
    text(f,25,456,'Errors are mean intensity RMSE on the two finest triplets. A larger penalty for wrong directions indicates greater sensitivity. Accuracy with correct labels is a separate test.',10.8,muted)
    save(f,'Directions')
if __name__=='__main__':deletion_plot();paired();direction()
def kernels():
    f=make(1420,572)
    z=np.load(O/'kernels.npz')
    local,point=z['local'],z['point']
    text(f,25,17,'What did each per-capture filter learn?',18,ink,True)
    text(f,25,56,'The 3×3 encoder shares these four filters across all lights. Their off-centre weights started at zero. The 1×1 control can only change its centre weight and bias.',11.3,muted)
    mm=np.abs(local).max()
    for q,m in enumerate(local):
        x=54+q*343
        text(f,x,111,'Query '+str(q+1),13.5,ink,True)
        ax=pane(f,x,146,255,255)
        ax.imshow(m,vmin=-mm,vmax=mm,cmap='RdBu',interpolation='nearest')
        for y in range(3):
            for j in range(3):
                ax.text(j,y,f'{m[y,j]:+.3f}',fontsize=13,ha='center',va='center',color='white' if abs(m[y,j])>.56*mm else ink,weight='bold' if (y,j)==(1,1) else 'normal')
        ax.set_axis_off()
        text(f,x,419,f'3×3 weight sum   {m.sum():+.3f}',11,colors['local'],True)
        text(f,x,445,f'1×1 weight           {point[q,0,0]:+.3f}',11,colors['point'],True)
    rectbox(f,25,493,1368,1,light)
    text(f,25,512,'Red weights subtract and blue weights add. The network applies a learned bias and a SiLU activation before light pooling. The filters alone cannot show how direction affects accuracy.',10.7,muted)
    save(f,'Filters')
if __name__=='__main__':kernels()
def training_plot():
    tab=pd.read_csv(D/'fit/train.csv')
    tab['count']=np.diff(np.r_[0,tab.step])
    tab['window']=((tab.step-1)//100+1)*100
    m=tab[['point','local']].pow(2).mul(tab['count'],axis=0).groupby(tab.window).sum()/100
    assert len(m)==100
    f=make(1350,531)
    text(f,25,14,'Training on the same crops  /  10,000 updates each',17.2,ink,True)
    text(f,25,53,'Each update uses four crops from the same 2,048 simulated scenes. Both models see the same illumination subsets. Lower error is better.',11,muted)
    ax=pane(f,90,151,718,260)
    for idx,key in enumerate(('point','local')):
        c=colors[key]
        text(f,90+idx*230,101,names[key],12,c,True)
        ax.plot(m.index,m[key]**.5,c=c,lw=1,alpha=.25)
        ax.plot(m.index,m[key].rolling(5).mean()**.5,c=c,lw=2.2)
    ax.grid(c=light)
    ax.set_ylabel('Training amplitude RMSE',labelpad=10)
    ax.set_xlabel('Weight updates',labelpad=8)
    ax.set_xlim(0,10000)
    ax.set_ylim(.055,m.max().max()**.5+.005)
    ax=pane(f,918,151,379,260)
    text(f,900,101,'Reduction in error with 3×3',12,ink,True)
    blocks=m.groupby((m.index-1)//1000+1).mean()**.5
    pct=100*(1-blocks.local/blocks.point)
    ax.bar(pct.index,pct,color=[sea if v>0 else rust for v in pct])
    ax.set_xlabel('Thousands of updates',labelpad=8)
    ax.set_xticks(pct.index)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(100,decimals=1))
    ax.axhline(0,c=ink,lw=1);ax.grid(c=light,axis='y')
    text(f,25,483,'Faint lines show 100-update intervals. Solid lines show the trailing 500 updates. Each column compares one block of 1,000 updates.',10.8,muted)
    save(f,'Training')
if __name__=='__main__':training_plot()
def altered():
    f=make(1509,530)
    text(f,24,14,'One stack, different illumination labels  /  Finest bars',17.5,ink,True)
    text(f,24,53,'The four reconstructions on the right use the same trained 3×3 model. The last column removes contrast only in the first layer of each capture.',11.1,muted)
    for i,(key,title) in enumerate([('truth','Ground truth'),('point','1×1 control'),('correct','3×3 correct'),('wrong_angle','3×3 shuffled'),('rotate90','3×3 rotated 90°'),('constant_patch','3×3 flat patches')]):
        x=149+i*224
        text(f,x+106,100,title,12,colors['point' if key=='point' else 'ref' if key=='truth' else 'local'] if i<3 else ink,True,'center')
        for j,seed in enumerate([592300,923900]):
            with np.load(O/f'probes_{seed}.npz') as p:
                val=(p[key].astype('d')/.55)**2
                y=139+144*j
                if i==0:text(f,24,y+42,['Rings 01','Spiral 01'][j],12,ink,True)
                for m,triplet in enumerate(np.hsplit(val,2)):
                    show(f,x+108*m,y,104,triplet,1.7,False,'nearest')
    rectbox(f,25,414,1450,1,light)
    text(f,24,439,'Shuffling or rotating the illumination directions preserves each radial distance. The measured pixel values stay fixed.',11,muted)
    text(f,24,469,'Flat patches replace all eight neighbours by the centre sample. Later spatial attention still processes the whole image. This intervention was absent from training.',10.8,muted)
    save(f,'Altered')
if __name__=='__main__':altered()
