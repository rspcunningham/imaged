import torch,time,numpy as np
from network import Network
torch.set_num_threads(4)
for k in ['pixel','slide','wide','both']:
    torch.manual_seed(1846)
    net=Network(k)
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0001)
    train=[]
    for step in range(16):
        x=torch.rand(10,97,28,28).contiguous(memory_format=torch.channels_last)
        y=torch.rand(10,64,64)
        t=time.perf_counter();opt.zero_grad(set_to_none=True)
        loss=(net(x)-y).square().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),.15);opt.step()
        train.append(time.perf_counter()-t)
    print(k,'median',np.median(train[4:]),'mean',np.mean(train[4:]))
