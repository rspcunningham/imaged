from plot import values,D,OUT
import base64,json,numpy as np
def pack(a):
    q=np.rint(np.maximum(a,0)*8192)
    assert q.max()<=65535
    encoded=base64.b64encode(q.astype('<u2').tobytes()).decode()
    assert np.max(abs(np.frombuffer(base64.b64decode(encoded),dtype='<u2').reshape(q.shape)/8192.-a.clip(min=0)))<=1/16384
    return encoded
data={}
for n in [200,500,1000]:
    a,b,c,d=values(n)
    assert a.shape==(325,240) and all(z.shape==(1300,960) for z in [b,c,d])
    data.update(raw=pack(a),net=pack(c))
    data['original'+str(n)]=pack(b)
    data['gd'+str(n)]=pack(d)
html=(D/'viewer.in.html').read_text().replace('__DATA__',json.dumps(data))
(OUT/'July-chart-viewer.html').write_text(html)
