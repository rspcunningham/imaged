"""Render intensity arrays on a reproducible scale, and save data for the HTML viewer."""
from pathlib import Path
import base64, io, json, argparse
import numpy as np
from PIL import Image
import pandas as pd
from figures import plt, NAVY, MUTED, RED, BLUE, init, finish
HERE=Path(__file__).resolve().parent
EXTENT=1.4

def intensity(folder):
    with np.load(folder/'fit.npz') as p:
        im=np.abs(p['object'].astype('complex128'))**2
    white=im[648:832,416:596]
    return im/white.mean()

def prepare(snapshot,target):
    target.parent.mkdir(exist_ok=True,parents=True)
    im=intensity(snapshot)
    display=im.reshape(448,2,448,2).mean(axis=(1,3))
    Image.fromarray(np.rint(np.clip(display/EXTENT,0,1)*255).astype('uint8')).save(target)

def static(results,tables,out):
    c=pd.read_csv(tables/'curves.csv').set_index('step')
    f=plt.figure(figsize=(12.2,7.4),facecolor='white')
    f.text(.04,.942,'Reconstructed detail and texture over time',fontsize=18,weight='bold')
    f.text(.04,.887,'One example from fold 0  /  Same intensity scale relative to the mean of the white patch',fontsize=11.5,color=MUTED)
    for j,step in enumerate([50,200,500,1000]):
        im=intensity(results/f'fold0/step{step:04d}')
        a=f.add_axes([.037+j*.238,.519,.215,.297])
        # Area averages for display, all metrics use the original complex fields.
        a.imshow(im,cmap='gray',vmin=0,vmax=EXTENT,interpolation='antialiased')
        a.set_axis_off()
        a.set_title(f'{step:,} updates',fontsize=11,pad=7)
    a=f.add_axes([.083,.171,.383,.247]); b=f.add_axes([.572,.171,.38,.247])
    init(a,'White-patch variation  ·  lower is flatter')
    init(b,'Response at known bar frequencies')
    a.plot(c.index,100*c.white_cv,lw=2.2,color=RED)
    a.yaxis.set_major_formatter(lambda x,pos:f'{x:.0f}%')
    for key,lab,color in [('g8_median','Group 8',RED),('g9_median','Group 9',BLUE)]:
        b.plot(c.index,c[key],color=color,label=lab,lw=2.2)
    b.set_ylim(bottom=0)
    for ax in (a,b):
        ax.axvline(200,ls=':',c=MUTED,lw=1)
    b.legend(frameon=False,fontsize=10,loc='lower right')
    f.text(.04,.033,'Curves average the folds. The bar response is a fitted sinusoidal amplitude. Stronger contrast alone cannot establish greater fidelity.',color=MUTED,fontsize=10.3)
    finish(f,out,'objects')

def embed(tables,out,cache):
    d=pd.read_csv(tables/'folds.csv')
    r=pd.read_csv(tables/'regions_folds.csv').rename(columns={'white':'white_err','g8':'bars8_err','g9':'bars9_err'})
    b=pd.read_csv(tables/'controls.csv').groupby(['step','fold'],as_index=False).calibrated_interpolation.mean()
    joined=d.merge(r,on=['step','fold'],validate='one_to_one').merge(b,on=['step','fold'],validate='one_to_one')
    assert len(joined)==len(d)
    fields=['step','fold','train','held','held_relative','objective','g8_median','g9_median','white_cv','white_err','bars8_err','bars9_err','calibrated_interpolation']
    payload=[]
    for k,group in joined.groupby('fold'):
        entries=[]
        for rec in group.sort_values('step')[fields].to_dict('records'):
            path=cache/f"fold{k}/step{rec['step']:04d}.png"
            rec['image']=base64.b64encode(path.read_bytes()).decode('ascii')
            entries.append(rec)
        payload.append(entries)
    markup=(HERE/'viewer.html.in').read_text().replace('__IMAGED_DATA__',json.dumps(payload,separators=(',',':'),allow_nan=False))
    (out/'checkpoints.html').write_text(markup)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--tables',type=Path,default=HERE/'tables')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--cache-only',action='store_true')
    args=p.parse_args()
    for ready in sorted(args.results.glob('fold*/step*/ready')):
        snap=ready.parent
        target=args.cache/snap.parent.name/(snap.name+'.png')
        if not target.exists():prepare(snap,target)
    if not args.cache_only:
        static(args.results,args.tables,args.out)
        embed(args.tables,args.out,args.cache)
