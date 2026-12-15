import csv,time
from pathlib import Path
def report():
    rows=list(csv.DictReader(open('fit/train.csv')))
    total=sum(float(r['seconds']) for r in rows)
    steps=int(rows[-1]['step'])
    print('Finished through',steps,'at',time.ctime())
    for left in list(range(0,steps,2000)):
        group=[r for r in rows if left<int(r['step'])<=left+2000 and int(r['step'])>=100]
        if group:
            print('Block ending',group[-1]['step'],*(k+' '+str(round((sum(float(r[k])**2 for r in group)/len(group))**.5,5)) for k in ['linear','nonlinear','attention']))
    if steps<10000:print('Estimated remaining training seconds',round((10000-steps)*(float(rows[-1]['seconds'])-float(rows[-10]['seconds']))/900))
if __name__=='__main__':report()
