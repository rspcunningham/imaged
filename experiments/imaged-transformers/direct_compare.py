from figures import *
def compare():
    tab=pd.read_csv(D/'independent.csv')
    t=tab.pivot(index='scene',columns='method',values='interior')
    t['cold_first_estimate']=pd.read_csv(D/'cold_direct.csv').set_index('scene').direct_interior
    assert not t.isna().any().any()
    print('Mean interior RMSE',t.mean().to_dict())
    print('Wins over direct',int((t.cold<t.cold_first_estimate).sum()))
    t.to_csv(D/'direct_tests.csv')
    assert np.max(abs(np.load(D/'cold_replay.npy')-read('syn','cold')))<1.e-4
    july=[read('july','cnn'),np.load(D/'july_cold_direct.npy').astype(float),read('july','cold')]
    syn=[read('syn','cnn'),np.load(D/'cold_direct.npy').astype(float),read('syn','cold')]
    rows=[]
    keys=['cnn','direct','cold']
    f=plt.figure(figsize=(1112/96,623/96))
    lab(f,24,15,'Cold diffusion   /   First clean prediction versus eight reverse steps',ink,17,True)
    lab(f,24,53,'The middle panel takes the clean image predicted at maximum degradation, before any reverse update.',mute,11)
    for i,(s,j) in enumerate(zip(syn,july)):
        im=july_intensity(j)
        rims=[100*(im[y+688:y+702,u+16:v+16].mean(1).max()-1) for u,v,y in EDGES]
        row=dict(method=keys[i],**score(s),july_rim=np.mean(rims))
        rows.append(row)
        x=34+i*358
        lab(f,x,100,['Frozen CNN','First clean prediction','Eight reverse steps'][i],[color[1],'#984515',color[3]][i],14,True)
        show(f,x,137,328,328*325/240,crop(im,rect),1.3,True)
        lab(f,x,585,f'July rim  {np.mean(rims):.1f}   %'.replace('   %','%'),mute,11)
    save(f,'cold-control',192)
    frame=pd.DataFrame(rows)
    print(frame.to_string(index=False))
    frame.to_csv(D/'cold_control.csv',index=False)
if __name__=='__main__':compare()
