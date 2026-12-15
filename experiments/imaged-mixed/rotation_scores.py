from analyze import *
df=read('rotated')
base=read('pairs')
assert df.shape[0]==2048
r=df[df.angle==0].set_index(['seed','model']).sort_index()
b=base.set_index(['seed','model']).sort_index()
for k in ('mse','projection','change','blind_mse','delta_mse','shared_mse'):
    np.testing.assert_allclose(r[k],b[k],atol=2.e-6,rtol=0)
out=[]
for (angle,arm),d in df.groupby(['angle','model']):
    out.append(dict(angle=angle,model=arm,max_camera_error=d.max_camera_error.max(),**pair_stat(d)))
store_csv('rotation_summary',out)
print(read('rotation_summary').round(6).to_string(index=False))
