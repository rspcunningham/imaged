"""Exploratory control. Compare directly reading the first cold estimate against the reverse process."""
from cold_check import *
@torch.no_grad()
def main():
    m=load('cold')
    tag=sha(D/'cold.pt')
    ph=Physics(360)
    y=torch.from_numpy(np.load(J/'observations.npy'))
    c=back(y[None].clamp_min(0))[0]
    a=direct(ph,y,c,m)
    np.save(D/'july_cold_direct.npy',a.numpy())
    assert sha(D/'cold.pt')==tag
    print('Cold July direct prediction checked')
if __name__=='__main__':main()
