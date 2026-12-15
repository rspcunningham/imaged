"""Write the report tables directly from the validated output."""
from compare import pd,np,P,CODES,STARTS
def load(k):return pd.read_csv(P/'tables'/(k+'.csv'))
def board(title,columns,lines):
    return '\n'.join([title,'','| '+' | '.join(columns)+' |','|:---|:---|'+'---:|'*(len(columns)-2)]+
                     ['| '+' | '.join(line)+' |' for line in lines])+'\n'
def main():
    d=load('diagnostics').merge(load('validation'),on=['start','method','step'],how='left')
    s=load('by_step')
    m=load('by_loss')
    qa=load('audit');references=load('replay');check=load('validation')
    rows=[];match=[];detail=[];score=[];changes=[]
    for st,init in zip(STARTS,['Original','Smooth']):
        for c,method in zip(CODES,['Sigmoid + Adam','Direct + Adam','Sigmoid + GD','Direct + GD']):
            q=d[(d.start==st)&(d.method==c)].set_index('step')
            v=q.loc[1000]
            k=[init,method]
            pct=lambda x:f'{x:.1%}'
            rows.append(k+[pct(q.loc[n].halo) for n in [50,200,500,1000]]+[f'{100*(v.halo-q.loc[200].halo):+.1f}'])
            p=m[(m.start==st)&(m.method==c)&np.isclose(m.mse,5e-6,atol=1e-12)].iloc[0]
            match.append(k+[f'{p.step:.1f}',pct(p.halo),pct(p.nearest_halo),pct(p.clear_2)])
            detail.append(k+[f'{v.core_amplitude_rms:.2%}',pct(v.dark_adjacent),pct(v.clear_2),pct(v.dark_zero),pct(v.trough)])
            score.append(k+[f'{v.original_solver*1e6:.4f}',f'{v.held*1e6:.4f}',f'{v.physical_intensity_rmse:.4f}',
                       f'{v.g9_rmse:.4f}',pct(v.excess_planted)])
        for a,g,method in [('sa','da','Adam'),('sg','dg','GD')]:
            f=d[(d.start==st)&(d.step==1000)].set_index('method')
            w=m[(m.start==st)&np.isclose(m.mse,5e-6,atol=1e-12)].set_index('method')
            changes.append([init,method,f'{100*(f.loc[a].halo-f.loc[g].halo):.1f}',f'{100*(w.loc[a].halo-w.loc[g].halo):.1f}'])
    txt="""# Which part of the solver amplifies the halo?

[Comparison](comparison.png) · [Reconstruction crops](crops.png) · [Edge profiles](profiles.png) · [Design](design.md) · [Code and data guide](reproduce.md)

**Direct amplitude reduced overshoot under both optimizers and from both initializations.** A halo appeared in every condition. Swapping Adam for ordinary full-batch gradient descent (GD) left the large sigmoid halo in place. The direction of change from 200 to 1,000 updates switched when we changed how the solver represented and constrained amplitude.

The experiment uses one noiseless synthetic target and one angular split. We fit only amplitude with the phase, pupil, gains and backgrounds known. All eight fits used the same 97 training LEDs, with ring 3 excluded. The other 32 LEDs served only for evaluation. The opaque mask was never supplied to the optimizer. We compared direct amplitude projected into [0, 1] after every step with an unconstrained logit mapped through a sigmoid.

![Results at equal steps and equal loss](comparison.png)

"""
    txt+=board('## Peak intensity above white',['Start','Method','50','200','500','1,000','Change from 200 (pp)'],rows)
    txt+="""
The score is the mean of 12 individual peak intensities divided by the white patch mean, minus one. For each peak we average the central 45 object pixels along each edge of three unplanted squares and take the maximum in the first 14 pixels outside. A sharp, perfect reconstruction scores zero. The original start uses the nearest-neighbor central image. The second start caps that image at its measured white level and smooths it once before training. This removes existing overshoot and changes edge width and grid structure together.

"""
    txt+=board('## Equal loss',['Start','Method','Updates to 5 × 10⁻⁶','Peak','Nearest recorded peak','First two white rows'],match)
    txt+="""
The threshold is a common point in the sequence of loss levels in the design. The reported values use linear interpolation in log MSE between consecutive updates at the first downward crossing. The nearest observed estimate checks sensitivity to interpolation. All available thresholds and bracketing values are in [by_loss.csv](tables/by_loss.csv).

"""
    txt+=board('### Reduction from switching to direct amplitude, in percentage points',['Start','Optimizer','At 1,000 updates','At MSE 5 × 10⁻⁶'],changes)
    txt+="""
![Common scale intensity crops](crops.png)

"""
    txt+=board('## Where the error goes at 1,000 updates',['Start','Method','Core RMS amplitude','Inside two rows','Outside two rows','At zero','Trough'],detail)
    txt+="""
The core RMS is amplitude in the central 39 × 39 pixels relative to true clear amplitude. Inside and outside are mean **intensities** in the two rows on either side of the true edge relative to true white. Their targets are 0% and 100%, respectively. At zero measures the fraction of all pixels in the three opaque squares sitting exactly at the lower bound. The trough is measured over rows 12–24 outside the edge relative to the fitted white patch.

Direct fits recovered much darker interiors and brought the first two nominally white rows closer to white. The last two nominally black rows were brighter in the direct fits. A single average over the whole black square obscures these opposing effects. The edge still has finite width. The first two exterior rows are the rows whose isolated errors pushed the rim brighter in Experiment 1.

![Mean edge profiles and interior amplitude](profiles.png)

"""
    txt+=board('## Prediction and object fidelity at 1,000 updates',['Start','Method','Train × 10⁶','Held out × 10⁶','Intensity RMSE','G9 RMSE','Planted excess'],score)
    txt+="""
Train and held out are mean squared errors in square-root intensity, computed with the original ImAGeD code and true calibration. Intensity RMSE uses known true white over the full chart. G9 is the mean intensity RMSE in the six fine-bar regions after normalizing by the fitted white reference. Planted excess is the difference in mean peak between the two deliberately rimmed squares and the three ordinary squares. Its target is 18 percentage points. These checks guard against mistaking simple blur or removal of all bright details for recovery.

## What the intervention isolates

For GD, a sigmoid with amplitude a = σ(z) gives an approximate amplitude update −η [a(1−a)]² ∂L/∂a. We chose a logit learning rate 16 times the direct rate, so the two first-order steps agree at amplitude 0.5 away from a bound. At amplitude 0.05 the sigmoid step is only 3.61% as large for the same physical gradient. At 0.01 it is about 0.16%. This calculation describes plain GD. Adam's adaptive denominator and stored moments change the dynamics.

This is evidence for amplification by the combined parameterization and bound handling. Projection can put a pixel exactly at zero, while sigmoid attenuates motion near the bounds. The experiment changes both properties together. It does not establish how much is due to either one, identify the origin of the remaining halo, or establish that the physical data have the same mechanism. Rates were locally matched after a stability check and held constant across starts. No claim is made about every possible learning rate. The 12 edges are paired checks on a single chart.

## Numerical checks

"""
    txt+=f"""All eight runs completed 1,000 updates with identical initial amplitude arrays within each start. The first 20 steps of each accelerated trajectory were checked against PyTorch pilots. Maximum differences were {qa.loss_max_relative_difference.max():.3g} in relative loss and {100*qa.peak_max_absolute_difference.max():.3g} percentage points in overshoot. The largest relative loss discrepancy against the original forward model at the 48 independently rescored checkpoints was {check.rel_diff.max():.3g}. The largest relative amplitude difference over the seven stored original baseline checkpoints was {references.relative_amp_delta.max():.3g}. See the [numerical checks](tables/validation.csv) and [reference replay](tables/replay.csv).
"""
    (P/'README.md').write_text(txt)
if __name__=='__main__':main()
