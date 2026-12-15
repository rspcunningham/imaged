"""Checkpoint diagnostics for both 40k schedules. Endpoints are fixed in advance."""
from figures import *
import matplotlib.ticker as mt
history=pd.read_csv(D/'history.csv')
summary=pd.read_csv(D/'summary.csv')
assert len(history)==32
f=fig(1280,795)
lab(f,23,12,'Does translation sensitivity fade with training?',ink,17.1,True)
lab(f,23,50,'Each point uses the same 64 input shifts. Lines track the two long runs. The shorter schedules finish at the hollow diamonds.',mute,11)
for j,case in enumerate(['syn','july']):
    for i,field in enumerate(['rms_shift','shift_vs_contrast','score_mean']):
        ax=pane(f,83+j*638,144+i*202,515,125)
        ax.grid(axis='y',color=grid);ax.set_axisbelow(True)
        lab(f,83+j*638,106+i*202,('Synthetic' if j==0 else 'July')+'   /   '+['Intensity variation from shifting','Variation relative to local contrast','Mean error on the finest bars' if j==0 else 'Mean strength of the finest stripes'][i],ink,11.9,True)
        for k,short in [('long','base'),('both','more')]:
            t=history[(history.chart==case)&(history.run==k)]
            ax.plot(t.updates/1000,t[field],color=colors[k],lw=2.3,marker='o',ms=4.7,label=f'{SHAPES[k][0]:,} scenes')
            ref=summary[(summary.chart==case)&(summary.model==short)].iloc[0][field]
            ax.plot(10,ref,marker='D',mfc='white',mec=colors[k],mew=1.9,ms=7,zorder=10)
        ax.yaxis.set_major_locator(mt.MaxNLocator(4))
        if i<2:ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.set_xticks(range(5,41,5),[f'{n}k' for n in range(5,41,5)])
        ax.margins(x=.055,y=.15)
        if i==2:ax.set_xlabel('Training updates')
        if j==0 and i==0:
            f.legend(*ax.get_legend_handles_labels(),ncol=2,loc='upper right',bbox_to_anchor=(.987,.994),frameon=False)
lab(f,23,744,'Zero variation means the registered outputs agree. A model can reduce variation by blurring the bars, so contrast and error matter too.',mute,10.4)
lab(f,23,768,'The two 10k endpoints use their own cosine decay schedules. They are separate fits from the 10k checkpoints on the long schedules.',mute,10.4)
save(f,'training',192)
