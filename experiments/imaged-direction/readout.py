"""A positive control for reading orientation only, with explicit class supervision."""
from pairs import pair,O
import numpy as np
import torch,torch.nn as nn
import json,csv
torch.set_num_threads(1)
torch.manual_seed(87166)
def features(first,count,n):
    data=[]
    for i in range(count):
        y,k,_,s=pair(first+i,n)
        assert abs(s['high'][0,0])>abs(s['high'][0,1])
        assert abs(s['high'][1,0])<abs(s['high'][1,1])
        moments=np.column_stack([y.mean((1,2)),y.std((1,2))])
        data.append(np.concatenate([k,np.broadcast_to(moments,(2,*moments.shape))],axis=-1))
    return torch.from_numpy(np.stack(data)).float()
train=features(0,4096,18)
test=features(100000,128,24)
mu=train.mean((0,1,2));sd=train.std((0,1,2))
head=nn.Sequential(nn.Linear(4,24),nn.SiLU(),nn.Linear(24,24),nn.SiLU(),nn.Linear(24,1))
def logit(x):return head((x-mu)/sd).sum(-2).squeeze(-1)
opt=torch.optim.AdamW(head.parameters(),lr=.006)
for step in range(1200):
    x=train[torch.randint(4096,(16,))]
    y=logit(x)
    loss=nn.functional.binary_cross_entropy_with_logits(y,torch.tensor([1.,0.])[None].expand_as(y))
    opt.zero_grad();loss.backward();opt.step()
torch.save(dict(model=head.state_dict(),mean=mu,sd=sd),O/'orientation.pt')
with torch.inference_mode():
    direct=logit(test)
    wrong=logit(torch.cat([test.flip(1)[...,:2],test[...,2:]],-1))
    assert torch.equal(wrong,direct.flip(1))
    def acc(x):
        scores=x*torch.tensor([1.,-1.])
        return float(.5+.5*scores.sign().mean())
    perm=torch.randperm(test.shape[2])
    mixed=torch.cat([test[:,:,perm,:2],test[...,2:]],-1)
    info=dict(parameters=sum(v.numel() for v in head.parameters()),accuracy=acc(direct),
              swapped=acc(wrong),identical_k=acc(direct[:,:1].expand_as(direct)),
              randomized=float(np.mean([acc(logit(torch.cat([test[:,:,torch.randperm(97),:2],test[...,2:]],-1))) for _ in range(20)])))
    print(info)
    (O/'orientation.json').write_text(json.dumps(info,indent=2))
    with (O/'orientation.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['seed','A_logit','B_logit'])
        for i,(a,b) in enumerate(direct.numpy()):w.writerow([100000+i,a,b])
