"""Summarize held-out and training performance for matching folds.
Extra test using only within-ring median calibration from training LEDs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HOLD = ROOT.parent/'imaged-heldout'/'results'
MODES = ['zero','ring','learned']


def zero_shot(folder, info, mode, pixels, y):
    fit = np.load(folder/mode/'parameters.npz')
    k = np.array([int(name[4:6]) for name in info['fit']])
    views = info['withhold']
    pred = np.load(folder/mode/'pred.npy',mmap_mode='r')
    rows=[]
    for ind,name in enumerate(views):
        ring = int(name[4:6])
        gain = np.median(fit['gains'][k==ring]).item()
        offset = np.median(fit['offsets'][k==ring]).item()
        pred_amp = np.sqrt(np.maximum(gain*pred[ind][pixels].astype(float)+offset+0.01,0))
        mse = np.mean((pred_amp-y[ind])**2)
        rows.append(dict(fold=info['fold'],mode=mode,filename=name,ring=ring,
                         median_gain=gain,median_offset=offset,unseen_mse=mse))
    return rows


def compare():
    out = []
    records=[]
    pixels = np.load(HOLD/'mask_codes.npy')>=0
    assert pixels.sum()==30976
    for folder in sorted(HOLD.glob('fold*')):
        if not all((folder/m/'views.csv').is_file() for m in MODES):
            continue
        info=json.loads((folder/'views.json').read_text())
        n=info['fold']
        y=np.sqrt(np.maximum(np.load(folder/'held.npy')[:,pixels].astype(float)+.01,0))
        assert len(info['fit'])==109 and len(info['withhold'])==36
        assert not set(info['fit']).intersection(info['withhold'])
        for mode in MODES:
            raw=pd.read_csv(folder/mode/'views.csv')
            ac=raw[raw.calibration=='affine'].copy()
            ac=ac.merge(raw[raw.calibration=='gain'][['filename','amplitude_mse']].rename(
                columns={'amplitude_mse':'gain_only_mse'}),on='filename',validate='one_to_one')
            ac=ac.merge(pd.DataFrame(zero_shot(folder,info,mode,pixels,y)),
                        on=['mode','filename','fold','ring'],validate='one_to_one')
            assert len(ac)==36 and np.isfinite(ac.amplitude_mse).all()
            out.append(ac)
            fit=json.loads((folder/mode/'fit.json').read_text())
            params=np.load(folder/mode/'parameters.npz')
            pupil=float(params['cutoff'][0])*4*2.7*.525/1.12
            records.append(dict(fold=n,mode=mode,train_max=info['max_train'],train_mse=fit['final_loss'],
                                white_cv=fit['white_cv'],pupil_na=pupil,
                                **{k:ac[k].mean() for k in
                                   ('amplitude_mse','relative_mse','gain_only_mse','unseen_mse','flat_mse')}))
    data=pd.concat(out,ignore_index=True)
    data.to_csv(ROOT/'paired_views.csv',index=False)
    summary=pd.DataFrame(records)
    summary.to_csv(ROOT/'by_fold.csv',index=False)
    summary.groupby('mode',sort=False).mean(numeric_only=True).drop(columns=['fold','train_max']).to_csv(ROOT/'models.csv')
    assert len(data)==len(data[['filename','mode']].drop_duplicates())
    fields=['amplitude_mse','relative_mse','gain_only_mse','unseen_mse','flat_mse']
    byring=data.groupby(['ring','mode'])[fields].mean()
    byring.to_csv(ROOT/'rings.csv')
    pairs=data.rename(columns={'ring':'led_ring'}).pivot(index=['fold','filename','led_ring'],columns='mode', values='amplitude_mse').reset_index()
    # Diagnostic only. The primary comparison includes every LED.
    impact=pairs[['fold','filename','led_ring']].copy()
    impact['led_mse_gap']=pairs.learned-pairs.ring
    impact['gap_after_omission']=(impact.led_mse_gap.sum()-impact.led_mse_gap)/(len(impact)-1)
    impact['percent_after_omission']=100*impact.gap_after_omission*(len(impact)-1)/(pairs.ring.sum()-pairs.ring)
    impact.sort_values('percent_after_omission').to_csv(ROOT/'influence.csv',index=False)
    rows=[]
    for a,b in [('learned','zero'),('ring','zero'),('learned','ring')]:
        for mask,name in [(pairs.led_ring>0,'all'),(pairs.led_ring<=2,'inner 1-2'),
                          (pairs.led_ring==3,'transition 3'),(pairs.led_ring>=4,'outer 4-6')]:
            s=pairs[mask]
            rows.append(dict(candidate=a,reference=b,views=name,count=len(s),
                             lower_count=int((s[a]<s[b]).sum()),reference_mse=s[b].mean(),
                             candidate_mse=s[a].mean(),percent_change=100*(s[a].mean()/s[b].mean()-1)))
    pd.DataFrame(rows).to_csv(ROOT/'pairs.csv',index=False)
    print(summary.round(6).to_string(index=False))
    print(pd.DataFrame(rows).round(6).to_string(index=False))

if __name__=='__main__':
    compare()
