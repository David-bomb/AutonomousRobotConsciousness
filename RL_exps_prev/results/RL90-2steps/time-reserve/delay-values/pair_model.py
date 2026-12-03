"""Compare a proposed action directly with the actual wave9 proposal at the same ordinary view."""
from functools import lru_cache
try:from .value_model import torch,nn,ValueNet
except ImportError:from value_model import torch,nn,ValueNet
class PairNet(nn.Module):
    def __init__(self,drop=0.):
        super().__init__();self.drop=drop;ref=ValueNet();self.register_buffer('sg',ref.sg.clone());self.register_buffer('sa',ref.sa.clone())
        self.context=nn.Sequential(nn.Linear(293,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,64),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(64+6+22+8,72),nn.LayerNorm(72),nn.SiLU());self.compare=nn.Sequential(nn.Linear(64+72*3,112),nn.LayerNorm(112),nn.SiLU(),nn.Linear(112,64),nn.SiLU(),nn.Linear(64,33));self.register_buffer('ids',torch.eye(8))
    def forward(self,z,p,g,a,small,large,base):
        context=self.context(torch.cat((z.float(),(g.float()-100)/self.sg),1));prior=torch.cat([p[:,:,:3].float().log_softmax(-1),p[:,:,3:].float().log_softmax(-1)],2).clamp_min(-12)/4
        context=torch.nn.functional.dropout(context,p=self.drop,training=self.training)
        local=self.local(torch.cat(((a.float()-100)/self.sa,prior,small.float().clamp(-14,14)/5,large.float().clamp(-14,14)/5,self.ids[None].expand(len(z),-1,-1)),2));ref=local[torch.arange(len(z),device=z.device),base][:,None].expand_as(local)
        return self.compare(torch.cat((context[:,None].expand(-1,8,-1),local,ref,local-ref),2)).reshape(-1,8,11,3)
