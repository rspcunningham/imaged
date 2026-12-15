"""Held-out views only. Evaluate a fresh per-frame gain and constant offset for every condition."""
from common import *
import sys,json
sys.path.insert(0,str(J))
from evaluate import view_score
def evaluate(cache):
    rows=[]
    for k in range(4):
        path=J/'inputs'/f'fold{k}'
        inputs=json.loads((path/'meta.json').read_text())
        y=np.load(path/'observed.npy')[97:].astype(float)*inputs['train_scale']/inputs['center_scale']
        for f in sorted(cache.glob(f'f{k}_*.npy')):
            pred=np.load(f)
            for frame,p,o in zip(inputs['withhold'],pred,y):
                stats=view_score(p.astype(float).clip(min=0.),o)
                rows.append(dict(fold=k,view=frame,ring=int(frame[4:6]),condition=f.stem[3:],**stats))
        print(k,flush=True)
    data=pd.DataFrame(rows)
    assert len(data)==11*128 and data['view'].nunique()==128
    data.to_csv(T/'led_scores.csv',index=False)
    m=data.pivot_table(index='condition',columns='ring',values='mse')
    print('mean raw',m.loc['base'])
    print('mean relative change in MSE per ring',((m/m.loc['base']-1)*100).round(2).to_string())
if __name__=='__main__':evaluate(Path(sys.argv[1]))
