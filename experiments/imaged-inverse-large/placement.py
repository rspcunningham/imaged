"""Exploratory test across the sixteen placements of the chart on a 4x grid."""
from bench import *
@torch.no_grad()
def run(names):
    nets={n:load(n) for n in names}
    rows={n:[] for n in nets}
    for dy in range(4):
        for dx in range(4):
            # The edges of the chart are blank. The full amplitude and phase move together.
            s=torch.roll(truth,(dy,dx),(0,1))
            ph=torch.roll(phase,(dy,dx),(0,1))
            data=(render(s,ph)+.01).sqrt()
            for name,net in nets.items():
                # Undo the exact applied displacement for scoring only. No alignment search.
                pred=torch.roll(invert(net,data),(-dy,-dx),(0,1))
                m=scores(pred)
                z=(pred.numpy().astype(float)/WHITE)**2
                ref=(truth.numpy().astype(float)/WHITE)**2
                bars=[]
                for b in TEST:
                    if b['element']==3:
                        q,_,_=mask(b)
                        bars.append(dict(**stripe(z,b),rmse=np.mean((z[q]-ref[q])**2)**.5))
                m.update(finest_rmse=np.mean([b['rmse'] for b in bars]),finest_passes=sum(b['passes'] for b in bars),
                    finest_strong=sum(b['strong'] for b in bars),finest_margin=min(b['minimum'] for b in bars))
                assert np.isfinite(list(m.values())).all()
                rows[name].append(dict(method=name,dy=dy,dx=dx,**m))
    for name,tab in rows.items():
        table('placement_'+name,tab)
        print(name,'false halo range',min(v['halo'] for v in tab),max(v['halo'] for v in tab),'recovered gaps',sum(v['finest_passes'] for v in tab),'/ 64',flush=True)
if __name__=='__main__':run(sys.argv[1:] or FITS)
