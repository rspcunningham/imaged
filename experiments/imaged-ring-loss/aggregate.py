"""Pair every illumination's training appearances with its out-of-fold score."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,default=HERE.parent/'imaged-no-ring3')
    args=parser.parse_args()
    train=pd.read_csv(HERE/'training_by_fold.csv')
    held=pd.read_csv(args.experiment/'results'/'views.csv')
    held=held[(held['mode']=='learned')&(held.calibration=='affine')].copy()
    held=held[['filename','ring','fold','amplitude_mse']].rename(columns={'fold':'held_out_fold','amplitude_mse':'held_out_mse'})
    held.sort_values(['ring','filename']).to_csv(HERE/'held_out.csv',index=False)
    assert len(train)==388 and len(held)==128 and held.filename.is_unique
    assert set(train.ring)=={0,1,2,4,5,6} and set(held.ring)=={1,2,4,5,6}
    assert (held.filename.str.slice(7,9).astype(int)%4==held.held_out_fold).all()
    assert not train.duplicated(['filename','fold']).any()
    assert len(train.merge(held,left_on=['filename','fold'],right_on=['filename','held_out_fold']))==0
    paired=train.groupby(['ring','led','filename'],as_index=False).agg(
        training_mse=('training_mse','mean'),n_training_folds=('training_mse','size'))
    paired=paired.merge(held,how='left',on=['ring','filename'],validate='one_to_one')
    paired['held_out_fold']=paired.held_out_fold.astype('Int64')
    assert (paired.held_out_mse.isna()==(paired.ring==0)).all()
    assert (paired.n_training_folds==3+(paired.ring==0).astype(int)).all()
    assert len(paired)==129
    paired.to_csv(HERE/'by_led.csv',index=False)
    summary=paired.groupby('ring',as_index=False).agg(
        unique_leds=('led','size'),train_appearances=('n_training_folds','sum'),
        held_out_leds=('held_out_mse','count'),training_mse=('training_mse','mean'),held_out_mse=('held_out_mse','mean'))
    summary['percent_difference']=100*(summary.held_out_mse/summary.training_mse-1)
    assert summary.held_out_leds.tolist()==[0,8,12,24,36,48]
    saved=pd.read_csv(args.experiment/'rings.csv')
    np.testing.assert_allclose(summary.held_out_mse[1:],saved.loc[saved['mode']=='learned'].sort_values('ring').amplitude_mse,atol=1e-14)
    check=pd.read_csv(HERE/'validation.csv')
    np.testing.assert_allclose(train.groupby('fold').training_mse.mean(),check.recomputed_after_last_update,rtol=1e-10)
    np.testing.assert_allclose(check.recomputed_after_last_update,check.logged_before_last_update,rtol=.001)
    summary.to_csv(HERE/'by_ring.csv',index=False)
    print(summary.to_string(index=False))
    print('Off-center means (MSE x 1000)',1000*paired.loc[paired.ring>0,['training_mse','held_out_mse']].mean())
    print(paired.sort_values('held_out_mse',ascending=False).head(5).to_string(index=False))

if __name__=='__main__': main()
