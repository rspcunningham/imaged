import base64,json
from study import *
def pack(a):
    q=np.rint(a.clip(min=0,max=7.999)*8192)
    buf=base64.b64encode(q.astype('<u2').tobytes()).decode()
    return dict(buf=buf,w=q.shape[1],h=q.shape[0])
data={}
for key,d in [('s',synthetic()),('j',july())]:
    for name,a in d.items():
        data[key+name+('1000' if name=='original' else '')]=pack(crop(a,rect) if key=='j' else a)
data['joriginal200']=pack(crop(july(200)['original'],rect))
assert len(data)==10
(P/'One-pass-viewer.html').write_text((D/'viewer.in.html').read_text().replace('__DATA__',json.dumps(data)))
