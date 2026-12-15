from plots import *
import sys
I=D/'inputs'
if len(sys.argv)>1:
    p=Path(sys.argv[1])/'captures'
    fr=np.load(p/'imG-00-00.npy').astype(float)-np.load(p/'darkG-00.npy').astype(float)
    g=(fr[1::2,::2]+fr[::2,1::2])/2
    np.save(I/'locator.npy',g.astype('float32'))
g=np.load(I/'locator.npy')
df=pd.read_csv(I/'targets.csv')
f=plt.figure(figsize=(12,7.45))
head(f,'Calibrating on a separate region of the same chart',
     'Green sensor samples from the central LED   /   No reconstruction pixels enter the coarse target measurements')
ax=f.add_axes([.04,.1,.462,.725]);show(ax,g,(0,19500))
ax.add_patch(Rectangle((200,124),112,112,facecolor='none',ec='#ffac5f',lw=2))
for q in df.itertuples():
    if q.element==3 and q.group==6:continue
    h=round((1.25+.16)*q.pitch/2)
    ax.add_patch(Rectangle((q.x-h,q.y-h),2*h,2*h,facecolor='none',ec='#00f9ec',lw=1.35))
ax.text(205,229,'Test crop',fontsize=9,color='white',bbox=dict(facecolor='#894200',alpha=.93,lw=0))
ax.text(135,302,'Group 6',ha='center',fontsize=10,color='white',bbox=dict(facecolor=teal,lw=0))
ax.text(495,331,'Group 5',ha='center',fontsize=10,color='white',bbox=dict(facecolor=teal,lw=0))
ax=f.add_axes([.566,.596,.402,.207])
style(ax,'A   Inferred gain relative to bright-field')
d=pd.read_csv(T/'sensitivity.csv')
v=pd.read_csv(T/'paired_sensitivity.csv').groupby('variant').mean()
base=pd.read_csv(T/'object.csv').query('step==1000 and arm=="SN"')
pos=np.arange(3)
for j,(name,values,c) in enumerate([('Free at 1,000',[base[f'gm{i}'].mean() for i in [4,5,6]],red),
                            ('Coarse pairs',v.loc['primary',['ring4','ring5','ring6']],teal),
                            ('Geometry',list(json.loads((I/'geometry.json').read_text())['0'].values()),blue)]):
    ax.bar(pos+(j-1)*.235,values,width=.21,color=c,label=name)
ax.set(xticks=pos,xticklabels=['Ring 4','Ring 5','Ring 6'],ylim=(0,1.06),yticks=[0,.5,1.])
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.49),ncol=3,frameon=False,columnspacing=1.35,handlelength=1.2,fontsize=9.2)
b=pd.read_csv(T/'angle_check.csv').query('na==0.15').groupby(['condition','ring']).pearson.mean().unstack('ring')
ax=f.add_axes([.566,.222,.402,.198])
style(ax,'B   Correlation with measured bar scattering')
for j,(key,cap,c) in enumerate([('nominal','Nominal angles',blue),('measured','With measured tilt',teal),('reversed','Reversed tilt','#9daebb')]):
    ax.bar(pos+(j-1)*.235,b.loc[key],width=.21,color=c,label=cap)
ax.set(xticks=pos,xticklabels=['Ring 4','Ring 5','Ring 6'],ylim=(0,1.03),yticks=[0,.5,1.])
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.54),ncol=3,frameon=False,columnspacing=1,handlelength=1.1,fontsize=9.0)
f.text(.048,.038,'Cyan outlines mark seven matched pairs. Panel B compares the predicted and measured differences in power between the two orientations.',color=muted,size=9.5)
save(f,'calibration')
