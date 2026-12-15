"""Plot the direct sensitivity measurement and the band perturbation separately."""
from replay_plot import *
from scipy.fft import fft2,ifft2
def main():
    ct=R.parent/'imaged-conditioning'/'tables'
    q=pd.read_csv(ct/'radial.csv').query("loss=='sqrt' and coordinate=='amplitude' and q>=32 and q<=56")
    f=setup('Bright-field sensitivity and the scale of the halo',
            'July chart   /   Four angular splits   /   Original fits after 1,000 updates   /   Ring 3 excluded',5.7)
    a=f.add_axes([.077,.26,.369,.478])
    a.set_title('Adding a faint amplitude grating',size=12)
    a.set_xlim(31,57);a.set_ylim(0,3.15)
    a.axvspan(38,44,color='#E8EFF4')
    a.axvline(42.4,lw=1.3,color=MUTED,linestyle=':')
    for tag,clr,label in [('BF',BLUE,'Bright field'),('DF',ORANGE,'Dark field')]:
        v=q[q.views==tag].sort_values('q')
        a.plot(v.q,1000*v.fixed,'o-',lw=2.25,color=clr,label=label,ms=5)
    a.grid(axis='y',color=LINE)
    a.set_xticks([32,38,42,46,50,56])
    a.legend(loc='upper right',frameon=False,fontsize=10)
    a.set_xlabel('Grating frequency in cycles per field')
    a.set_ylabel('Squared sensitivity   × 1,000')
    a.text(42,2.8,'42.4',color=MUTED,ha='right',size=9)
    b=f.add_axes([.573,.26,.38,.478])
    b.set_title('Scaling the existing 37–60 band',size=12)
    b.set_xlim(-16,35);b.set_ylim(.05,1.95)
    b.grid(axis='y',color=LINE)
    b.axhline(1,color=MUTED,ls='--',lw=1)
    b.axvline(0,color=MUTED,ls=':',lw=1.3)
    b.set_yticks([.25,.50,.75,1,1.25,1.5,1.75])
    b.set_xticks([-10,0,10,20,30])
    b.set_xlabel('Object pixels from the edge')
    b.set_ylabel('Mean intensity relative to white')
    fq=np.fft.fftfreq(896)*896
    r=np.rint(np.hypot(fq[:,None],fq[None,:]))
    profiles=[]
    for k in range(4):
        z=np.load(J/'results'/f'fold{k}'/'SN'/'1000.npz')['object'].astype(complex)
        h=ifft2(fft2(z)*((r>=37)&(r<=60)))
        profiles.append([profile(z+alpha*h) for alpha in [.1,0,-.1]])
    arr=np.array(profiles)
    for j,(tag,col) in enumerate([('+10%',ORANGE),('Fitted',INK),('−10%',TEAL)]):
        curve=arr[:,j].mean((0,1))
        b.plot(np.arange(-25,36),curve,color=col,lw=2.25,label=tag)
    b.legend(loc='upper right',frameon=False,fontsize=9.6)
    peaks=arr[:,:,:,25:39].max(3).mean((0,2))-1
    assert np.allclose(peaks,[.81307,.71750,.62494],atol=1e-4)
    f.text(.052,.124,'Across 38–44 cycles the bright-field contribution falls 85%.',size=10.1,color=BLUE,weight='bold')
    f.text(.052,.080,'The dark-field contribution changes by less than 1%.',size=9.8,color=MUTED)
    f.text(.535,.124,'Mean individual peaks rise from 71.7% to 81.3% above white.',size=10.1,color=ORANGE,weight='bold')
    f.text(.535,.080,'Decreasing the band by 10% lowers the mean peak to 62.5%.',size=9.8,color=MUTED)
    finish(f,'mechanism')
if __name__=='__main__':main()
