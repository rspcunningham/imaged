from survey import *
def run_replay(cache):
    data=np.load(cache/'transfer.npz')
    a=[]
    for ring,sl in [(1,slice(0,8)),(2,slice(8,20))]:
        d=data['d'][:,sl]
        for key in data.files:
            if key=='d':continue
            arm,n=key.split('_')
            v,_=scan(data[key][sl],d)
            a.append(dict(ring=ring,arm=arm,step=n,**v))
    b=pd.DataFrame(a)
    b.to_csv(ROOT/'tables'/'replay_arcs.csv',index=False)
    print(b.round(3).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=ROOT/'cache')
    run_replay(parser.parse_args().cache)
