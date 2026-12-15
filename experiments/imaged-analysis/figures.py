"""Render figures from the held-out runs and the independent local tests."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from detail_test import patch_params, white_box, prepare_counterfactuals

ROOT = Path(__file__).resolve().parent
RES = ROOT.parent/'imaged-heldout'/'results'
MODES = ['zero','ring','learned']
INK, SUB, GRID = '#17283f','#4d6175','#dadfe6'
BLUE, ORANGE,GRAY = '#006a78','#c3481f','#738098'
mpl.rcParams.update({'font.size':11,'axes.labelcolor':INK,'text.color':INK,
    'axes.titleweight':'bold','axes.edgecolor':GRID, 'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False, 'ytick.color':SUB,
    'xtick.color':SUB, 'xtick.major.size':0,'ytick.major.size':0, 'font.family':'DejaVu Sans'})


def example(save):
    if save.is_file() and not (RES/'fold0/ring/object.npy').is_file():
        return np.load(save)['intensity']
    t=json.loads((ROOT/'inputs/mtf_template.json').read_text())
    m=json.loads((ROOT/'inputs/info.json').read_text())
    roi=next(r for r in t['bar_rois'] if (r['group'],r['element'],r['orientation'])==(8,3,'X'))
    pitch=1000*m['sensor_pixel_size']/m['magnification']
    k=np.r_[0:46,-46:0]
    b=patch_params(roi,pitch,k)
    w=white_box(roi,t['normalization_rois']['white'],pitch,k)
    z=np.load(RES/'fold0/ring/object.npy').astype('complex128')
    base=z[b['block']]
    blank=z[w['block']]
    change=next(d for orient,label,d in prepare_counterfactuals(b,z) if (orient,label)==('aligned','full'))
    inserted=blank-change
    inserted/=np.maximum(1.,np.abs(inserted))
    im=np.abs(np.stack([base,base+change,blank,inserted]))**2
    np.savez_compressed(save,intensity=im)
    return im


def details():
    f=pd.read_csv(ROOT/'effects_by_scale.csv')
    d=f[f['mode']=='ring'].pivot(index=['group','element'],columns='contrast',values='percent_change')
    n=int(pd.read_csv(ROOT/'paired_views.csv').filename.nunique())
    labels=[f'{500/2**(g+(e-1)/6):.2f}' for g,e in d.index]
    im=example(ROOT/'example.npz')
    fig=plt.figure(figsize=(11.5,5.5),facecolor='white')
    fig.text(.04,.921,'Can unseen measurements tell when we change a detail?',size=18,weight='bold',color=INK)
    fig.text(.04,.86,f'One resolution target   /   {n} held-out LED views   /   Shared background per ring',size=11.5,color=SUB)
    for i,txt in enumerate(['Fitted bars','Weakened bars','Fitted white patch','Inserted pattern']):
        ax=fig.add_axes([.04+.158*(i%2),.485-.34*(i//2),.142,.27])
        ax.imshow(im[i],vmin=0,vmax=.38,cmap='gray',interpolation='nearest')
        ax.set_axis_off()
        ax.set_title(txt,fontsize=10,pad=6,color=INK)
    fig.text(.19,.062,'One example  ·  fold 0, group 8, element 3',ha='center',size=9.3,color=SUB)
    ax=fig.add_axes([.433,.205,.53,.525])
    x=np.arange(len(d))
    ax.axhline(0,color=INK,lw=1)
    for y,c,m,label in [(d.aligned_full,BLUE,'o','Weaken bars'),(d.injected_plus,ORANGE,'D','Insert in white'),
                        (d.aligned_boost,GRAY,'s','Strengthen bars')]:
        ax.plot(x,y,label=label,lw=2.2,ms=6,c=c,marker=m,clip_on=False)
    ax.set_ylim(-6,60)
    ax.set_yticks(np.arange(0,61,10))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.set_xticks(x,labels,fontsize=10)
    ax.grid(axis='y',color=GRID,lw=.7)
    ax.set_axisbelow(True)
    ax.set_xlabel('Nominal bar width (µm)   ·   finer to the right',labelpad=11)
    ax.set_title('Change in local prediction error',loc='left',pad=30,fontsize=12)
    ax.legend(bbox_to_anchor=(0.,1.026,1.,.15),ncol=3,loc='lower left',mode='expand',frameon=False,fontsize=10,
              borderaxespad=0,borderpad=0,handlelength=1.75)
    fig.text(.698,.062,'Each point pools both orientations. Positive values mean worse predictions.',size=9.3,color=SUB,ha='center')
    fig.savefig(ROOT/'details.png',dpi=165)
    plt.close(fig)


def comparison():
    f=pd.read_csv(ROOT/'paired_views.csv')
    scores=pd.read_csv(ROOT/'models.csv').set_index('mode').loc[MODES]
    per_ring=f.groupby(['ring','mode']).amplitude_mse.mean().unstack()
    fig=plt.figure(figsize=(11,4.9),facecolor='white')
    fig.text(.04,.91,'How well do the reconstructions predict unseen views?',size=18,weight='bold')
    fig.text(.04,.84, f'July target   /   {f.filename.nunique()} held-out views   /   Lower error is better',color=SUB)
    ax=fig.add_axes([.09,.22,.42,.49])
    ix=per_ring.index.to_numpy()
    for key,c,offset,label in [('ring',BLUE,-.18,'Per ring'),('learned',ORANGE,.18,'Per LED')]:
        diffs=100*(per_ring[key]/per_ring.zero-1)
        ax.bar(ix+offset,diffs,.34,color=c,label=label)
    ax.axhline(0,c=INK,lw=.95)
    ax.set_xticks(ix)
    ax.set_xlabel('Illumination ring',labelpad=8)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.grid(axis='y',color=GRID,lw=.7)
    ax.set_axisbelow(True)
    ax.set_title('Change in error vs. zero background',loc='left',pad=28,size=12)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.),frameon=False,ncols=2,borderaxespad=0)
    ax=fig.add_axes([.622,.22,.335,.49])
    ax.set_title('Mean error across all views',loc='left',pad=28,size=12)
    ax.text(0,1.04,'Amplitude MSE × 1,000',transform=ax.transAxes,color=SUB)
    for i,(m,c,txt) in enumerate(zip(MODES,[GRAY,BLUE,ORANGE],['Zero','Per ring','Per LED'])):
        y=2-i
        val=scores.loc[m,'amplitude_mse']*1000
        ax.barh(y,val,.5,color=c)
        ax.text(val+.025,y,f'{val:.3f}',va='center',color=INK,size=11)
    ax.set_xlim(0,1.2*scores.amplitude_mse.max()*1000)
    ax.set_yticks([2,1,0],['Zero','Per ring','Per LED'])
    ax.set_xlabel('Training background model',labelpad=8)
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    fig.text(.04,.045,'Each withheld view gets the same two calibration parameters. The object and pupil stay fixed.',size=10,color=SUB)
    fig.savefig(ROOT/'prediction.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    details()
    comparison()
