from sets import *
import time,sys
torch.set_num_threads(int(sys.argv[1]))
net=Continuous('alt')
b=4; n=81
opt=torch.optim.AdamW(net.parameters(),lr=.0018,foreach=True)
x=torch.rand(b,n,24,24)*.2+.12
k=K0[:n][None].repeat(b,1,1)
t=time.time()
for i in range(12):
    opt.zero_grad(set_to_none=True)
    z=net(x,k); z.square().mean().backward()
    opt.step()
    if i in (1,11):
        print(i,'elapsed',time.time()-t,'cpu',time.process_time(),flush=True)
        t=time.time()
