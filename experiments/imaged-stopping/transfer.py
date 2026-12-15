"""Select with one scoring protocol and evaluate the fixed choice with another."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def meta(out):
    v=pd.read_csv(out/'scores.csv').query("group!='train'")
    c=pd.read_csv(out/'controls.csv')
    df=v.merge(c[['fold','filename','step','median','angular']],on=['fold','filename','step'],validate='one_to_one')
    fields={'support':'mse','angular':'angular','median':'median'}
    rec=[]
    for k,fold in df.groupby('fold'):
        for select_on,score_on in [('A','B'),('B','A')]:
            val=fold[fold.group==select_on].groupby('step')[list(fields.values())].mean()
            test=fold[fold.group==score_on].groupby('step')[list(fields.values())].mean()
            for policy,field in fields.items():
                step=int(val[field].idxmin())
                for target,column in fields.items():
                    rec.append(dict(fold=k,choose_on=select_on,score_on=score_on,criterion=policy,evaluation=target,
                          step=step,mse=test.loc[step,column],ref200=test.loc[200,column],ref1000=test.loc[1000,column]))
    data=pd.DataFrame(rec)
    data.to_csv(out/'transfer_by_fold.csv',index=False)
    cols=['criterion','evaluation']
    summary=data.groupby(cols,as_index=False)[['mse','ref200','ref1000']].mean()
    for r in [200,1000]:
        summary['percent_vs_'+str(r)]=100*(summary.mse/summary['ref'+str(r)]-1)
    summary.to_csv(out/'transfer.csv',index=False)
    ref=pd.read_csv(out/'choice_comparison.csv')
    for r in [200,1000]:
        np.testing.assert_allclose(summary.query("criterion=='support' and evaluation=='support'")['percent_vs_'+str(r)].item(),
                    ref[ref.reference==f'step{r}'].percent_change.item(),atol=1e-7)
    print('Percent change versus fixed step 200, negative favors selection')
    print(summary.pivot(index='criterion',columns='evaluation',values='percent_vs_200').round(3).to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'tables')
    meta(p.parse_args().out)
