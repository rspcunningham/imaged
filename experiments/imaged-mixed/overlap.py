"""Quantify frequency overlap separately from camera layout overlap."""
from common import *
from pairs import setup_pair
from collections import Counter
def key(s):
    return (tuple(s['refs'].flatten())+tuple(s['high'].flatten()),tuple(s['high'].flatten()),tuple(sorted(map(tuple,s['k'][0]))))
def audit():
    freq=Counter();high=Counter();seen=set();rows=[]
    for i in list(range(4096))+list(range(200000,200032))+list(range(100000,100128)):
        s=setup_pair(i)
        f,h,k=key(s)
        assert k not in seen
        seen.add(k)
        if i<4096:
            freq[f]+=1;high[h]+=1
        elif i<200000:
            rows.append(dict(seed=i,exact_frequency_count=freq[f],high_count=high[h],changed_lights=s['hot'].sum()))
    store_csv('overlap',rows)
    print(len(seen),'distinct layouts')
    for name in ('high_count','exact_frequency_count'):
        print(name,'absent',sum(r[name]==0 for r in rows))
if __name__=='__main__':audit()
