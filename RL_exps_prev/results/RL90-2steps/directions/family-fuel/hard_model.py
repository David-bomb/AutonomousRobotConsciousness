"""Additional private nonlinear residual for each of the four matched experts."""
try:from .model import torch,nn,F,Experts
except ImportError:from model import torch,nn,F,Experts
class HardExperts(Experts):
    def __init__(self):
        super().__init__();self.private=nn.Parameter(torch.empty(4,64+24+3,32));self.bias=nn.Parameter(torch.zeros(4,32));self.out=nn.Parameter(torch.zeros(4,32,3));nn.init.normal_(self.private,std=.09)
    def forward(self,latent,prior,geo,actions):
        g=(geo.float()-100)/self.scale_g;aa=(actions.float()-100)/self.scale_a;context=self.context(torch.cat([latent.float(),g],1));routing=self.router(torch.cat([context,g[:,:22]],1));bs=len(g);shared=context[:,None,:].expand(-1,8,-1);prior=prior.float();lp=prior.log_softmax(-1).clamp_min(-10)/3
        local=torch.cat((shared,aa,self.actions[None].expand(bs,-1,-1),lp),-1);base=self.action(local).reshape(bs,8,4,3)
        private=F.silu(torch.einsum('bad,kdh->bakh',torch.cat((shared,aa,lp),-1),self.private)+self.bias)
        experts=prior[:,:,None]+base+torch.einsum('bakh,khz->bakz',private,self.out);mix=torch.logsumexp(experts.log_softmax(-1)+routing.log_softmax(-1)[:,None,:,None],2);return mix,experts,routing
