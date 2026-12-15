from figures import *

def deletion():
    f=fig(1528,452)
    lab(f,22,12,'Remove one stripe and repeat the entire measurement',ink,17,True)
    lab(f,22,51,'The synthetic chart is changed one pattern at a time. Both sides of each pair are independent one-pass reconstructions from 97 views.',mute,11)
    tab=pd.read_csv(D/'deletion.csv')
    for i,k in enumerate(MODELS+['cnn']):
        x=129+i*233
        lab(f,x,96,NAMES[k],colors[k],13,True)
        lab(f,x,126,'Present',mute,10.5);lab(f,x+112,126,'Removed',mute,10.5)
        a=get(k,'syn')
        for j,ax in enumerate('XY'):
            cy=(341,470)[j]
            base=a[cy-32:cy+32,460:524]
            post=(np.load(D/k/f'deleted_{ax}.npy')/.55)**2
            row=tab[(tab.model==k)&(tab.axis==ax)].iloc[0]
            y=151+j*137
            for m,(frame,score) in enumerate([(base,row.before),(post,row.after)]):
                show(f,x+m*112,y,101,101,frame,1.7,False,'nearest')
                lab(f,x+m*112+50.5,y+104,f'{score:.1%}',colors[k],10.5,True,'center')
    for i,s in enumerate(['Vertical','Horizontal']):lab(f,20,194+i*137,s,ink,11.4,True)
    lab(f,22,427,'Values show the centre intensity of the middle stripe. The ideal values are 0% with the stripe and 100% after removal.',mute,10.7)
    save(f,'deleted',192)

def learning():
    f=fig(1230,548)
    lab(f,24,13,'Training and performance on 64 other scenes',ink,17,True)
    lab(f,24,50,'All runs use the same optimizer schedule, simulations and crop coordinates. Lower error is better.',mute,11.2)
    a=pane(f,88,140,481,288)
    a.grid(axis='y',color=grid)
    a.set_title('Training   /   Central crop',loc='left',weight='bold',pad=14)
    a.set_ylabel('Amplitude RMSE');a.set_xlabel('Training updates',labelpad=10)
    for k in MODELS:
        tab=pd.read_csv(D/k/'training.csv')
        y=np.sqrt(np.square(tab.loss_rmse.to_numpy().reshape(-1,5)).mean(axis=1))
        a.plot(tab.step.to_numpy()[4::5],y,color=colors[k],label=NAMES[k],lw=2)
    a.set_ylim(top=.116)
    a.legend(loc='best',frameon=False,fontsize=9.6,ncol=2)
    a.set_xticks(np.arange(0,10001,2000),['0','2,000','4,000','6,000','8,000','10,000'])
    b=pane(f,789,140,385,288)
    b.grid(axis='x',color=grid)
    b.set_title('Test   /   64 simulated scenes',loc='left',weight='bold',pad=14)
    data=pd.read_csv(D/'independent.csv')
    for i,k in enumerate(MODELS+["cnn"]):
        s=data[data.model==k]
        for j,key in enumerate(['rmse','interior']):
            y=s[key].mean()
            b.barh(i+(.14 if j else -.14),y,height=.235,alpha=.45 if j else 1,color=colors[k])
            b.text(y+.001,i+(.14 if j else -.14),f'{y:.4f}',va='center',color=colors[k],fontsize=10.3)
    b.set_yticks(range(6),[NAMES[k] for k in MODELS+["cnn"]]);b.invert_yaxis()
    b.set_xlim(0,1.25*data.groupby('model').rmse.mean().max());b.set_xlabel('Mean amplitude RMSE',labelpad=10)
    lab(f,24,506,'Left, each point pools 500 updates. Right, dark bars use the whole scene and light bars exclude a 24-pixel border.',mute,10.8)
    save(f,'learning',192)
if __name__=='__main__':
    deletion();learning()
