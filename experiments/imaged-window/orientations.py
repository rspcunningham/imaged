"""Keep the two orientations separate. Preserve the fixed July chart coordinates."""
from figures import *
import json
keys=MODELS+['cnn']
def analyze():
    rows=[]
    for k in keys:
        s=pd.read_csv(D/k/'syn_shifts.csv').iloc[:64]
        j=pd.read_csv(D/k/'july_shifts.csv').iloc[:64]
        v=np.load(D/k/'syn_crops.npy')[:64].astype(float)**2/.55**2
        r=get('ref','syn')
        truth=np.stack([r[cy-32:cy+32,460:524] for cy in [341,470]])
        error=np.sqrt(((v-truth)[:,:,11:54,11:54]**2).mean(axis=(-1,-2)))
        np.testing.assert_allclose(error.mean(axis=1),s.finest_intensity_rmse,atol=1.e-6)
        for i,axis in enumerate('XY'):
            t=j['bf_'+axis]
            alt=j['recon_'+axis]
            rows.append(dict(model=k,orientation=['vertical','horizontal'][i],
                             syn_intensity_rmse=error[:,i].mean(),july_strength=t.mean(),
                             july_strength_min=t.min(),july_strength_max=t.max(),
                             july_original=t.iloc[0],july_alt_registration=alt.mean(),
                             plain_rim_pct=s.halo_percent.mean(),planted_rim_pct=s.planted_rim_percent.mean()))
    t=pd.DataFrame(rows)
    t.to_csv(D/'orientation.csv',index=False)
    return t
def draw(t):
    f=fig(1360,680)
    lab(f,22,11,'July   /   Do both sets of fine bars survive?',ink,17,True)
    lab(f,22,49,'Group 9.3 at the original origin. Lines trace the mean intensity across the bars. The scores below average all 64 input positions.',mute,11)
    for i,k in enumerate(keys):
        x=38+i*222
        lab(f,x,95,NAMES[k],colors[k],13.2,True)
        a=get(k,'july')
        show(f,x,130,202,121.2,crop(a,(546,309,576,327)),1.7,False,'nearest')
        b=pane(f,x,285,202,149)
        b.set_xlim(-1.25,1.25)
        b.set_ylim(-.04,1.72)
        b.set_xticks([-1,0,1])
        b.set_yticks([0,.5,1,1.5])
        b.tick_params(labelleft=i==0,labelsize=9)
        b.grid(axis='y',color=grid)
        pair=[r._replace(x=r.x+16,y=r.y+688) for r in LAYOUTS['bf'].itertuples() if r.name.startswith('9.3')]
        for q,entry in enumerate(pair):
            u,g,_=profile(a,entry)
            b.plot(u,g,lw=2.3,c=['#15679D','#AE4A19'][q])
            label=['Vertical','Horizontal'][q]
            val=t[(t.model==k)&(t.orientation==label.lower())].iloc[0].july_strength
            lab(f,x,478+q*31,label,['#15679D','#AE4A19'][q],11.7,True)
            lab(f,x+190,478+q*31,f'{val:.3f}',['#15679D','#AE4A19'][q],11.7,True,'right')
    lab(f,22,569,'The horizontal axis spans 2½ bar periods. Intensities are relative to clear white. The same estimated bar positions are used for every method.',mute,10.8)
    lab(f,22,598,'Stripe strength is the amplitude at the expected bar frequency. Peaks can move, so strong stripes alone cannot establish correct placement.',mute,10.8)
    lab(f,22,627,'The two traces average through the central part of the vertical and horizontal triplets respectively.',mute,10.8)
    save(f,'directions',192)
if __name__=='__main__':draw(analyze())
