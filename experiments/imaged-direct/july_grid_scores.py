from study import *
d=july()
rows=[]
for k in ['transformer','cnn']:
    data=np.load(D/f'{k}.shifts.npy',mmap_mode='r')
    ref=crop(np.load(D/f'july_{k}.npy').astype(float)**2,white).mean()
    for i,block in enumerate(data):
        # Hold the original white reference fixed to isolate the change at each feature.
        a=block.astype(float)**2/ref
        im=d[k].copy()
        im[860:1340,220:732]=a
        peaks=[]
        for u,v,y in EDGES:
            assert 860<=688+y and 688+y+14<1340 and 220<=u+16 and v+16<=732
            peaks.append(100*(im[688+y:688+y+14,u+16:v+16].mean(1).max()-1))
        row=dict(method=k,dy=i//8,dx=i%8,halo_percent=np.mean(peaks))
        for name,layout in LAYOUTS.items():
            scores=[bar_metrics(im,b._replace(x=b.x+16,y=b.y+688))['magnitude'] for b in layout.itertuples() if b.name.startswith('9.3')]
            row[name+'_modulation']=np.mean(scores)
        rows.append(row)
t=pd.DataFrame(rows)
t.to_csv(D/'july_grid.csv',index=False)
print(t.groupby('method')[['halo_percent','bf_modulation','recon_modulation']].agg(['min','median','max']).round(5).to_string())
