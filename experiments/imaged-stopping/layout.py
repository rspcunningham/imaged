"""Visualize the same test budget under three different angular sampling policies."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from figures import plt,title,finish,NAVY,BLUE,RED,MUTED,GRID
root=Path(__file__).resolve().parent
info=json.loads((root/'info.json').read_text())
pos={r['filename']:r['led_positions'][0] for r in info['captures'] if r['led_positions']}
metrics=pd.read_csv(root/'tables/design_summary.csv').set_index('design')
fig=plt.figure(figsize=(12.4,6.25),facecolor='white')
title(fig,'Changing the angular gap with a fixed test budget',
      'Fold 0 positions shown  /  97 training LEDs and 32 held out  /  Outcomes averaged over all four folds  /  Ring 3 excluded')
for j,(k,label) in enumerate([('interleaved','Every fourth LED'),('short_blocks','Blocks of two or three'),('quadrants','One quadrant')]):
    xc=.199+.30*j
    src=root/'splits.json' if j==0 else root/'tables'/f'proposal_{k}.json'
    s=json.loads(src.read_text())['folds'][0]
    ax=fig.add_axes([xc-.122,.318,.244,.444])
    ax.set_aspect('equal')
    ax.set_axis_off()
    for key in ['fit','withhold']:
        pts=np.array([[pos[x]['x'],pos[x]['y']] for x in s[key]])
        ax.scatter(*pts.T,c=BLUE if key=='fit' else RED,s=22 if key=='fit' else 37,marker='o' if key=='fit' else 'D',edgecolors='white',linewidths=.35)
    ax.set_title(label,fontsize=12,pad=7)
    m=metrics.loc[k]
    fig.text(xc,.277,f'{m.area_fraction:.2%} frequency coverage',ha='center',fontsize=11.3,weight='bold')
    fig.text(xc,.225,f'{m.mse*1000:.3f} interpolation loss',ha='center',fontsize=11.3,color=RED)
handles=[Line2D([],[],c=c,marker=m,markersize=6,ls='none',label=s) for m,c,s in [('o',BLUE,'Training'),('D',RED,'Held out')]]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.158),ncol=2,frameon=False,handletextpad=.25)
fig.text(.04,.083,'Coverage is the fraction of the union of nominal pupil disks retained by training. Loss is amplitude MSE × 1,000 after identical gain and offset calibration.',color=MUTED,fontsize=9.85)
fig.text(.04,.040,'Each image prediction linearly interpolates between the closest training LEDs on either side. Only the first design has fitted object reconstructions.',color=MUTED,fontsize=9.85)
finish(fig,root,'designs')
