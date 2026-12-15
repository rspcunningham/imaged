from pairs import *
from hashlib import sha256
import json
def check_bank():
    layouts=set()
    combinations=[]
    for count,offset,side in [(4096,0,18),(128,100000,24),(32,200000,24)]:
        settings=[]
        for j in range(count):
            y,k,t,s=pair(offset+j,side)
            ordered=sorted(map(tuple,s['k'][0].tolist()))
            sha=sha256(np.array(ordered).tobytes()).hexdigest()
            assert sha not in layouts
            layouts.add(sha)
            assert np.array_equal(np.linalg.norm(k[0],axis=1),np.linalg.norm(k[1],axis=1))
            assert np.array_equal(s['hot'],(k[0]!=k[1]).any(1))
            assert np.mean((t[0]-t[1])**2)>.001
            settings.append(dict(seed=offset+j,changed=int(s['hot'].sum()),
              layout=sha,frequency_ratio=float(np.linalg.norm(s['high'][0])/s['cutoff'])))
        print(offset,len(layouts),np.mean([r['changed'] for r in settings]),flush=True)
        combinations.extend(settings)
    (O/'pair_manifest.json').write_text(json.dumps(combinations))
if __name__=='__main__':check_bank()
