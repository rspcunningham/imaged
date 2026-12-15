"""Leave out one fold or radius from the score. No additional models are fit."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
data=pd.read_csv(ROOT/'paired_views.csv')
old=pd.read_csv(ROOT/'comparison'/'original_filtered.csv')
old=old[old.fold.isin(data.fold.unique())]
rows=[]
for label,df in [('original_filtered',old),('refitted',data)]:
    pairs=df.pivot(index=['fold','ring','filename'],columns='mode',values='amplitude_mse')
    tests=[('none','all',pairs)]
    for field in ['fold','ring']:
        for value in sorted(set(pairs.index.get_level_values(field))):
            tests.append((field,value,pairs[pairs.index.get_level_values(field)!=value]))
    for field,value,subset in tests:
        if len(subset)==0:continue
        rows.append(dict(procedure=label,exclude=field,excluded_value=value,
                         n=len(subset),led_lower=int((subset.learned<subset.ring).sum()),
                         per_led=subset.learned.mean(),shared=subset.ring.mean(),
                         percent_change=100*(subset.learned.mean()/subset.ring.mean()-1)))
result=pd.DataFrame(rows)
result.to_csv(ROOT/'sensitivity.csv',index=False)
print(result[result.procedure=='refitted'][['exclude','excluded_value','n','led_lower','percent_change']].round(3).to_string(index=False))

# The pupil cutoff is in cycles per object pixel. Convert to its equivalent
# numerical aperture using the same optics constants as the training code.
orig=pd.read_csv(ROOT/'comparison'/'original_by_fold.csv')
refit=pd.read_csv(ROOT/'by_fold.csv')
items=['fold','mode','pupil_na','white_cv','train_max']
pa=orig[items].merge(refit[items],on=['fold','mode'],suffixes=('_old','_new'),validate='one_to_one')
pa.to_csv(ROOT/'comparison'/'fit_diagnostics.csv',index=False)
