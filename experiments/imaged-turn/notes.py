from base import *
import pandas as pd
from turn_stats import read
def panel(d,field):
    return d.set_index('model').loc[list(ALL),field]
def tag(a):return a+' · '+TAGS[a]
def tbl(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| --- |'+' ---: |'*(len(header)-1)]+['| '+' | '.join(row)+' |' for row in rows])
def pct(x):return f'{x*100:.2f}%'
def tables():
    p=read('rotation_summary').set_index(['model','angle'])
    f=read('fresh_summary').set_index(['model','layout','mode'])
    c=read('summary').set_index(['model','layout'])
    j=read('july').set_index('model')
    o=read('ordinary').set_index('model')
    r=[]
    for a in ALL:
        r.append([tag(a),*[pct(p.loc[(a,ang),'gain']) for ang in (0,22.5,45,90)],pct(p.loc[(a,45),'choice']),pct(p.loc[(a,45),'skill'])])
    first=tbl(['Model','0°','22.5°','45°','90°','45° correct','45° error reduction'],r)
    r=[]
    for a in ALL:
        r.append([tag(a),*[pct(f.loc[(a,kind,m),'gain']) for kind in ('symmetric','disk') for m in ('true','sign_scramble')],*[pct(f.loc[(a,kind,'true'),'skill']) for kind in ('symmetric','disk')]])
    fresh=tbl(['Model','Symmetric','Scrambled','Disk','Scrambled','Sym. error reduction','Disk error reduction'],r)
    r=[];other=[];bar=[]
    for a in ALL:
        q=c.loc[(a,'rings')]
        r.append([tag(a),*[f"{c.loc[(a,k),'finest_intensity_rmse']:.4f}" for k in ['rings','angles','disk','spiral']],f"{o.loc[a,'interior']:.4f}"])
        other.append([tag(a),f'{q.finest_gaps_of_four:.2f}',pct(q.X),pct(q.Y),f'{q.response_rmse:.4f}',f'{q.shuffle_change:+.4f}',f'{q.halo_percent:.1f}%'])
        bar.append([tag(a),f"{j.loc[a,'rim']:.1f}%",f"{j.loc[a,'bf_strength']:.4f}",f"{j.loc[a,'recon_strength']:.4f}"])
    bars=tbl(['Model','24 rings','12 random angles','12 disks','8 spirals','32 other scenes'],r)
    delete=tbl(['Model','Gaps / 4','Vertical deleted','Horizontal deleted','Change RMSE','Angle shuffle Δ','Rim'],other)
    july=tbl(['Model','Halo','Contrast','Alternate registration'],bar)
    lines=['# Learning direction from rotated pairs','[Session recap](SESSION.md) · [Methods](README.md) · [All model scores](results/summary.csv) · [Effects with intervals](results/effects.csv)']
    if (HERE/'findings.md').exists():lines.append((HERE/'findings.md').read_text().strip())
    lines+=['![Overview](results/Overview.png)','## 1. Symmetric layout, held-out pairs',
        'Every model starts with F. O gets ordinary scenes only. P and L keep the paired orientation fixed. R and T rotate the pairs continuously. U and V also draw new paired positions across the disk. Δ adds difference loss to ordinary reconstruction loss. Each loss comparison uses identical training inputs.',
        'The first four scores measure the projected change along the true difference. Exact predictions score 100%. Identical predictions score zero. Correct choice scores individual outputs against both targets, with chance at 50%. Error reduction also penalizes unrelated changes, relative to returning the same image twice.',first,
        '![Angle scan](results/AnglesTest.png)','![Reconstructed differences](results/Rotation.png)',
        '[17 angles](results/angle_summary.csv) · [Pair accuracy, gain, errors and intervals](results/rotation_summary.csv) · [Matched contrasts](results/pair_effects.csv)',
        '## 2. Generalization to new objects at random angles',
        'The same 128 fresh object pairs are rendered under both layouts. Scrambling flips coordinate signs at random while retaining the radius of each light. The last two columns use the true coordinates.',fresh,
        '[All scores and intervals](results/fresh_summary.csv) · [Paired sign effects](results/sign_effects.csv)',
        '## 3. Unseen synthetic layouts',
        'The chart columns measure mean finest-triplet intensity RMSE. Lower is better. The last column uses interior amplitude RMSE on ordinary scenes and has different units. Images below show the first held-out layout of each kind.',bars,
        '![Original ring layouts](results/Rings-all.png)','![Disk layouts](results/Disk-all.png)',
        '[Spiral](results/Spiral.png) · [Different angles](results/Angles.png) · [Rotated layout](results/Turned.png) · [Nominal](results/Nominal.png)',
        '## 4. Erasing a stripe',
        'A 100% response would turn black to white at the erased location. Change RMSE also penalizes changes around the stripe. Angle shuffle Δ is the change in finest-bar RMSE when azimuths are randomly reassigned without altering radii. These numbers average all 24 ring setups.',delete,
        '![Stripe deletion](results/Deletion.png)','## 5. Frozen transfer to July',
        'Halo is excess edge brightness over white. Contrast measures the strength of a periodic pattern at the finest spacing. Its size alone cannot establish whether the bars are in the right place. July has no high-resolution ground truth.',july,
        '![July](results/July-all.png)','![Fine details](results/Details.png)',
        'This is one matched training run per condition. The confidence intervals reflect variation across objects or camera settings conditional on those weights. Repeated rotations of the same objects are not independent replications.']
    (HERE/'RESULTS.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':tables()
