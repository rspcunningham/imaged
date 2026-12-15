"""Plot July fit arrays and their measurements, using the archived four-split results."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.ticker import PercentFormatter
D=Path(__file__).resolve().parent
R=D.parent/'imaged-july-factorial'
s=pd.read_csv(R/'tables/means.csv').set_index(['arm','step']).sort_index()
v=pd.read_csv(R/'tables/straight_by_run.csv').query("registration=='bf' and region==9.3").groupby(['arm','step']).bend_rms.mean()
ink='#122F44';grey='#405e71'; colors=['#ad4629','#007769']
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,'font.size':10,'xtick.major.size':0,'ytick.major.size':0,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.top':False,'axes.axisbelow':True,'lines.solid_capstyle':'round'})
f=plt.figure(figsize=(12.4,6.08))
f.text(.038,.924,'The revised model reduces the halo and straightens the finest bars',size=17,weight='bold')
f.text(.038,.861,'July resolution chart    /    Four runs per model, each with a different set of LED images held back',size=11,color=grey)
for x,title in [(.150,'Edge halos'),(.38,'Finest bars'),(.665,'Halo brightness above white')]:
    f.text(x,.78,title,weight='bold',size=12)
f.text(.665,.433,'Sideways variation along a bar',weight='bold',size=12)
a=f.add_axes([.691,.536,.241,.205]); b=f.add_axes([.691,.179,.241,.205])
for j,(arm,text) in enumerate([('Old','Original'),('GAS','Revised')]):
    intensity=[]
    for k in range(4):
        obj=np.load(R/f'fits/fold{k}'/arm/'1000.npz')['object']
        I=abs(obj.astype(complex))**2
        intensity.append(I/I[648:832,416:596].mean())
    z=np.mean(intensity,axis=0)
    y=.456-.307*j
    f.text(.037,y+.15,text,weight='bold',color=colors[j],size=12)
    f.text(.037,y+.106,'1,000 updates',color=grey,size=9.3)
    for x,data in [(.149,z[459:626,446:706]),(.379,z[246:314,590:696])]:
        ax=f.add_axes([x,y,.215,.29])
        ax.imshow(data,cmap='gray',vmin=0,vmax=1.75,interpolation='nearest')
        ax.axis('off')
    for ax,data,unit in [(a,s.loc[arm].halo,'{:.1%}'),(b,v.loc[arm],'{:.2f} px')]:
        ax.plot(data.index,data.values,marker='o',color=colors[j],lw=2.5,ms=6)
        ax.annotate(unit.format(data.loc[1000]),(1000,data.loc[1000]),xytext=(6,0),textcoords='offset points',va='center',weight='bold',color=colors[j],size=10.1)
for ax in [a,b]:
    ax.set_xticks([200,500,1000],['200','500','1,000'])
    ax.set_xlim(160,1020)
    ax.grid(axis='y',color='#dce6eb',linewidth=.8)
    ax.tick_params(labelsize=9.5)
a.set_ylim(0,.8);a.set_yticks([0,.2,.4,.6,.8]);a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
b.set_ylim(0,.6);b.set_yticks([0,.2,.4,.6]);b.set_xlabel('Training updates',size=10)
f.text(.038,.068,'Each image averages the four reconstructions at the same brightness scale. The finest bars are shown enlarged.',size=9.6,color=grey)
f.text(.038,.031,'The plots average scores measured separately on each run. Smaller values are better on both plots.',size=9.6,color=grey)
f.savefig(D/'july.png',dpi=178,facecolor='white')
f.savefig('/tmp/july-overview-preview.png',dpi=86,facecolor='white')
