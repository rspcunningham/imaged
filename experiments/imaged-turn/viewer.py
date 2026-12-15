from plots_turn import *
import zlib,base64
def compress(z):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(z).tobytes(),5)).decode()
def pack(imgs):
    frames=[]
    for k in ALL:
        v=imgs[k]
        # Quantize amplitude for preview storage, perform tone mapping in the viewer.
        frames.append([v.shape[1],v.shape[0],compress(np.rint(np.sqrt(np.clip(v,0,4))*127.5).astype('uint8'))])
    return frames
def project(tag):
    out=dict(title=NAMES[tag],score=scores(tag),frames=pack(intensity(tag)),test=tag)
    if tag not in ('nominal','july'):
        d=read('stripes')
        d=d[(d.case==tag)&(d.seed==d[d.case==tag].seed.min())].set_index(['model','axis'])
        out['deletion']={}
        with np.load(RES/('delete_'+tag+'.npz')) as imgs:
            for axis in ('X','Y'):
                l=dict(before={},after={})
                for k in ALL:
                    first,last=(imgs[axis+k].astype('d')/.55)**2
                    l['before'][k]=first;l['after'][k]=last
                out['deletion'][axis]=dict(before=pack(l['before']),after=pack(l['after']),
                    score=['Ideal +100%']+[f'Change {100*d.loc[(a,axis),"delta"]:+.1f}%' for a in ARMS])
    return out
def run():
    data=dict(titles=['Ground truth']+[a+'   '+LABEL[a] for a in ARMS],colors=[COLORS[a] for a in ALL])
    data['charts']=[project(tag) for tag in ('july','aligned','disk','spiral','rotate','angles','nominal')]
    top,tail=(ROOT/'viewer.in.html').read_text().split('__DATA__')
    with (RES/'Compare.html').open('w') as f:
        f.write(top);json.dump(data,f,separators=(',',':'),ensure_ascii=False);f.write(tail)
    print('Wrote',len(data['charts']),'pages',flush=True)
if __name__=='__main__':run()
