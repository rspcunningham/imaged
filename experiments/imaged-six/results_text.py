from analysis import *
d=read('summary');j=read('july').set_index('model');s=d[d.layout=='rings'].set_index('model')
p=read('rotation_summary');a=read('axis');o=read('ordinary').set_index('model')
eff=read('effects'); gs=read('per_setup')
m=read('scenes')
def tab(cols,rows):
    line=lambda cells:'| '+' | '.join(cells)+' |'
    return '\n'.join([line(cols),line(['---']+['---:']*(len(cols)-1)),*[line(r) for r in rows]])
L=['## Training distributions and tests','', 'Each of the six 1×1 networks started with exactly the same weights and received 6,144 AdamW updates with ordinary amplitude MSE. Within each row, targets and order matched byte for byte. Within each column, the illumination positions and backgrounds were identical. The models received no training examples from the paired diagnostic, no difference loss and no July data.', '',
    f'The extra structures touched {100*m.crops.sum()/(N*REPS):.1f}% of supervised crops and changed {100*m.changed.mean():.1f}% of supervised amplitude values. They change feature density and contrast along with spatial frequency. [Methods](README.md) explain all targets, normalization and test splits.', '',
    '![Training examples](results/Training.png)','', '## Transfer to the synthetic chart','',
    'Each entry is average intensity RMSE at the two finest triplets. Lower is better. Random angles keep the radii from the ring layouts. The random disk redraws both angle and radius.', '',
    tab(['Model','24 rings','12 angles','12 disks','8 spirals','32 ordinary scenes¹'],[[k]+[f"{d[(d.layout==kind)&(d.model==k)].finest_intensity_rmse.iloc[0]:.4f}" for kind in ['rings','angles','disk','spiral']]+[f"{o.loc[k,'interior']:.4f}"] for k in ARMS]),
    '', '¹ The final column uses interior amplitude RMSE on separate ordinary objects, in different units from the bar scores.', '',
    '### Changing only the object distribution on rings','',
    'The intervals use matched resamples of whole setups. They describe variability across the tested microscope settings conditional on this training run. They do not include training-seed variability.', '']
rows=[]
for name in ['D-A','E-B','F-C','fine']:
    r=eff[(eff.layout=='rings')&(eff.measure=='finest_intensity_rmse')&(eff.effect==name)].iloc[0]
    rows.append([name if name!='fine' else 'Mean across three contrasts',f'{r.delta:+.4f}',f'{r.low:+.4f} to {r.high:+.4f}',f'{r.negative}/24'])
L+= [tab(['Comparison','Δ error','95% interval','Lower error'],rows),'',
    '## Removing the middle stripe','',
    'The 24 ring layouts use two separate erasures each. We simulated every view again and measured the change at the former centre stripe. The ideal response is +100%. Reversals count cases that moved in the wrong direction. Error over the entire change patch also penalizes spurious changes outside the stripe.', '',
    tab(['Model','Vertical','Horizontal','Reversals V / H','Change RMSE','Gaps out of 4','Ring rim'],[[k,f"{100*r.X:+.1f}%",f"{100*r.Y:+.1f}%",f"{round(24*r.X_reversal)} / {round(24*r.Y_reversal)}",f"{r.response_rmse:.4f}",f"{r.finest_gaps_of_four:.2f}",f"{r.halo_percent:.1f}%"] for k,r in s.iterrows()]),'',
    '![Stripe results](results/Deletion.png)','',
    '## Rotated pairs','',
    'Each angle reuses the same 128 pairs. The numbers below project the reconstructed amplitude difference onto the true difference. Identical outputs score zero and perfect recovery scores 100%.', '',
    tab(['Model','0°','22.5°','45°','90°'],[[k]+[f'{100*v:+.4f}%' for v in p[p.model==k].sort_values('angle').gain] for k in ARMS]),'',
    'F recovered a small but consistent component of the correct change. If given both outputs and both targets, the lower-error assignment was the right one on 91.4%, 80.5%, 82.8% and 93.0% of pairs respectively. This diagnostic cancels the error that both outputs have in common and only checks the sign of the projected change. Scoring each output against the two targets individually gave 49.6% to 51.6% across all conditions and angles.', '',
    '![Pair diagnostics](results/PairScores.png)','',
    '## July, without retraining','',
    'The halo estimate averages three exterior edges. Contrast is the first harmonic at the expected finest spacing. The two registrations give a check on how the region was chosen. Neither provides high-resolution ground truth.', '',
    tab(['Model','July rim','Contrast, bright-field alignment','Contrast, alternate alignment'],[[k,f"{r.rim:.1f}%",f"{r.bf_strength:.4f}",f"{r.recon_strength:.4f}"] for k,r in j.iterrows()]),'',
    '![July](results/July.png)','![Finest bars](results/Details.png)','',
    '### Full synthetic patterns','',
    'Each figure shows the first setup in the indicated test family. The captions in the figures are scores for that particular setup. The tables above average whole families.', '']
for name in ['Rings','Angles','Disk','Spiral','Turned','Nominal']:L+=['![Chart on '+name+'](results/'+name+'.png)','']
L+=['[Training curves](results/Curves.png) · [Pair images](results/Rotation.png) · [Setup scores](results/per_setup.csv) · [Effects](results/effects.csv) · [Direction tests](results/rotation_summary.csv) · [Deletion results](results/axis.csv) · [July](results/july.csv)']
(ROOT/'tables.md').write_text('\n'.join(L)+'\n')
