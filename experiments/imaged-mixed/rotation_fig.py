from figures import *
def rotation():
    data=np.load(RES/'rotation_images.npz')
    t=read('rotation_summary').set_index(['model','angle'])
    f=make(1472,1110)
    text(f,24,14,'Do the models follow a change of orientation?',18.6,ink,True)
    text(f,24,52,'The object and lights rotate together. Each row shows the true and predicted A − B for test pair 001 on a common scale.',11.9,muted)
    for i,key in enumerate(arms):
        x=183+i*258
        heading(f,x,99,key,fs=12.1)
        for j,angle in enumerate((0,22.5,45,90)):
            y=144+j*227
            if not i:
                text(f,24,y+65,f'{angle}°',19.5,ink,True)
                text(f,24,y+101,['Original','Off grid','Off grid','Quarter turn'][j],11.5,muted)
            v=data[('target' if key=='ref' else key)+'_'+str(angle)]
            panel(f,x+16,y,184,v[0]-v[1],.27,-.27,interp='bilinear',cmap='RdBu_r')
            if i:
                stat=t.loc[(key,angle)]
                label=f"Error reduction  {100*stat.skill if abs(stat.skill)>.0005 else 0.:.1f}%"
                text(f,x+108,y+190,label,11.0,color[key],ha='center')
    text(f,24,1057,'Percentages use all 128 pairs. Zero means the same squared error as predicting no change. Negative values mean more error. Perfect recovery gives 100%.',10.8,muted)
    export(f,'Rotations')
if __name__=='__main__':rotation()
