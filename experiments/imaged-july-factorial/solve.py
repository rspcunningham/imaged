"""Joint July fit. Three toggles G structured gains, A explicit alignment, S finite source."""
from engine import *
from imaged.core.pupil import Pupil
from imaged.core.object import Object
from imaged.core.nuisance import Backgrounds
import json,csv,sys,time
torch.set_num_threads(1)
def inputs(k):
    base=D/'inputs'/f'fold{k}'
    init=json.loads((base/'seed.json').read_text())
    names=json.loads((base/'names.json').read_text())
    ring=np.array([int(n[4:6]) for n in names])
    assert not (ring==3).any() and len(names)==129 and ring[0]==0
    angle=np.array([-np.pi/2-int(n[7:9])*2*np.pi/(ring==r).sum() for n,r in zip(names,ring)])
    return torch.from_numpy(np.load(base/'observed.npy')[:97].copy()),torch.tensor(ring),torch.tensor(angle,dtype=torch.float32),init
class Fit:
    def __init__(self,fold,label):
        y,r,t,init=inputs(fold)
        self.y=y; self.fold=fold; self.label=label
        self.obj=Object(y[None],4); self.bg=Backgrounds(y[None])
        self.pupil=Pupil(W,phase_radial_order=3,amplitude_radial_order=0,pupil_cutoff_cyc_per_px=init['pupil']/G)
        x,y1=init['inner']
        self.rinner=torch.tensor([x,y1,y1*2,y1*2.5,y1*3],requires_grad=True)
        self.rot=torch.tensor(init['rotation']*y1,requires_grad=True)
        self.scale=y1
        self.r=r;self.t=t
        # Six coefficients for log power as a smooth function of array position.
        a,b=r/6*torch.cos(t),r/6*torch.sin(t)
        self.basis=torch.stack([torch.ones_like(a),a,b,a*a+b*b,a*a-b*b,2*a*b],1)
        self.coeff=torch.zeros(6 if 'G' in label else M,requires_grad=True)
        self.mix='S' in label;self.align='A' in label
        self.nodes=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        self.width=torch.tensor(np.log(np.expm1(.75)),dtype=torch.float32,requires_grad=True)
        groups=[dict(params=[self.obj.raw_amplitude,self.obj.phase],lr=.1),dict(params=list(self.pupil.parameters()),lr=.01),
                dict(params=[self.coeff],lr=.035 if 'G' in label else .1),dict(params=list(self.bg.parameters()),lr=.1),
                dict(params=[self.rinner,self.rot],lr=.015)]
        if self.mix:groups.append(dict(params=[self.width],lr=.025))
        if self.align:
            grid=(torch.arange(G,dtype=torch.float32)-(G-1)/2)/G
            ygrid,xgrid=torch.meshgrid(grid,grid,indexing='ij')
            quad=(xgrid.square()+ygrid.square())*.5
            self.b=torch.stack([xgrid,ygrid,quad-quad.mean()]).reshape(3,-1)
            self.norm=self.b.square().sum(1)
            self.shift=torch.tensor([init['dx'],init['dy'],init['curve']],requires_grad=True)
            groups.append(dict(params=[self.shift],lr=.015))
        self.opt=torch.optim.AdamW(groups,weight_decay=0.)
        self.eng=Engine(y)
    def values(self):
        rot=self.rot/self.scale
        radii=torch.cat((self.t.new_zeros(1),self.rinner[:2],self.t.new_zeros(1),self.rinner[2:]))
        u=self.t+rot
        xy=radii[self.r][:,None]*torch.stack((torch.cos(u),torch.sin(u)),1)
        shifts=xy[:,None,:]
        if self.mix:shifts=shifts+self.nodes*torch.nn.functional.softplus(self.width)
        gains=torch.exp(self.basis@self.coeff if 'G' in self.label else self.coeff)
        self.allk=shifts; self.allg=gains
        if self.align:
            # Orthogonally remove the plane and radial quadratic from the residual phase.
            v=self.obj.phase.view(-1)
            aligned=v+(2*torch.pi*self.shift-(self.b@v)/self.norm)@self.b
            z=self.obj.raw_amplitude[0].sigmoid()*torch.exp(1j*aligned.view(G,G))
        else:z=self.obj()[0]
        return z,self.pupil()[0],gains[:M],self.bg.incoherent_intensity(),shifts[:M]
    def report(self,step,loss,vals):
        z,p,g,b,d=map(arr,vals)
        w=np.mean(np.abs(z[648:832,416:596])**2)
        peaks=[(abs(z[y:y+14,a:c])**2).mean(1).max() for a,c,y in [(484,544,225),(605,669,593),(243,290,588)]]
        shift=arr(self.shift) if self.align else [0.]*3
        out=dict(fold=self.fold,arm=self.label,step=step,loss=loss,white=w,halo=np.mean(peaks)/w-1,
            radius=float(self.pupil.pupil_cutoff_cyc_per_px.detach()[0])*G,
            dx=shift[0],dy=shift[1],curve=shift[2],width=float(torch.nn.functional.softplus(self.width.detach())) if self.mix else 0.,
            rotation=float(self.rot.detach())/self.scale)
        for j,radius in zip([1,2,4,5,6],arr(self.rinner)):
            out['r'+str(j)]=radius
            mask=arr(self.r[:M])==j
            out['gm'+str(j)]=np.exp(np.log(g[mask]).mean()-np.log(g[:16]).mean())
        return out
    def run(self,steps=1000):
        path=D/'fits'/f'fold{self.fold}'/self.label
        path.mkdir(exist_ok=True,parents=True)
        st=time.monotonic()
        with (path/'trace.csv').open('w',buffering=1) as stream:
            for step in range(steps+1):
                self.opt.zero_grad(set_to_none=True)
                vals=self.values()
                ell,gr=self.eng(vals)
                assert np.isfinite(ell)
                if step%10==0 or step==steps:
                    report=self.report(step,ell,vals);report['seconds']=time.monotonic()-st
                    if step==0:
                        writer=csv.DictWriter(stream,fieldnames=list(report));writer.writeheader()
                    writer.writerow(report)
                    if step%100==0 or step in (10,50) or step==steps:
                        print(self.fold,self.label,step,'loss %.7f halo %.3f width %.4f time %.1f'%(ell,report['halo'],report['width'],report['seconds']),flush=True)
                    if step in [200,500,1000] or step==steps:
                        z,p,g,b,sh=map(arr,vals)
                        tmp=path/'tmp.npz'
                        np.savez(tmp,object=z,pupil=p,gains=g,offsets=b,shifts=arr(self.allk),allg=arr(self.allg),coeff=arr(self.coeff),train_loss=ell,cutoff=report['radius']/G)
                        tmp.replace(path/f'{step:04d}.npz')
                if step==steps:break
                torch.autograd.backward(vals,gr)
                self.opt.step()
        (path/'done').touch()
if __name__=='__main__':
    for case in sys.argv[1:]:
        Fit(int(case[0]),case[1:]).run()
