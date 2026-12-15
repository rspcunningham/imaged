"""Report tabular results as Markdown using saved numerical records."""
import pandas as pd
from pathlib import Path
T=Path(__file__).resolve().parent/'tables'
p=pd.read_csv(T/'pooled.csv')
names={'SN':'Original','DS':'Direct + smooth','SS':'Sigmoid + smooth','DN':'Direct + original start'}
for key,r in [('Four splits',p),('First split',pd.read_csv(T/'factorial.csv'))]:
    print(key)
    print('| Updates | Fit | Rim | Trough | Held out | Edge regions | Fine bars | Bar response |')
    print('|---:|:---|---:|---:|---:|---:|---:|---:|')
    for v in r.itertuples():
        if key=='First split' and v.step!=1000:continue
        print(f'| {v.step:,} | {names[v.arm]} | {v.halo:.1%} | {v.trough:.1%} | {v.held*1000:.4f} | {v.edge*1000:.4f} | {v.g9_outer*1000:.4f} | {v.g9_median:.3f} |')
    print()
pair=pd.read_csv(T/'paired.csv')
print('| Measure at 1,000 | Lower | Mean loss change | Median LED change | Omitting each LED in turn |')
print('|:---|---:|---:|---:|---:|')
for key,metric,name in [('all','mse','Global'),('all','edge','Three edges'),('outer','g9','Group 9 under outer LEDs')]:
    x=pair[(pair.arm=='DS')&(pair.step==1000)&(pair.group==key)&(pair.metric==metric)].iloc[0]
    print(f'| {name} | {x.lower} / {x.n} | {x.change_pct:+.2f}% | {x.median_pct:+.2f}% | {x.min_leave_one_out_pct:+.2f}% to {x.max_leave_one_out_pct:+.2f}% |')
