"""One scalar function for each oriented Move. Only the public observation is encoded."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from navigator113 import SIDE, OFFSETS, encode, batch, Navigator as Backbone

# Starting at east, positive y points down. Mirroring reverses the order.
RING=((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))
RIM=((2,0),(2,1),(2,2),(1,2),(0,2),(-1,2),(-2,2),(-2,1),
     (-2,0),(-2,-1),(-2,-2),(-1,-2),(0,-2),(1,-2),(2,-2),(2,-1))

def frames():
    for dx,dy in OFFSETS:
        k=RING.index((dx,dy))
        for sign in (1,-1):
            u,v=dx/math.hypot(dx,dy),dy/math.hypot(dx,dy)
            # Column vectors give the forward and lateral projections.
            matrix=((u,-sign*v),(v,sign*u))
            close=[(0,0)]+[RING[(k+sign*j)%8] for j in range(8)]
            outer=[RIM[(2*k+sign*j)%16] for j in range(16)]
            yield matrix,close+outer,int(dx*dy!=0)

class Navigator(nn.Module):
    features=Backbone.features

    def __init__(self,channels=6,hidden=96):
        super().__init__()
        def fixed(key,value):
            self.register_buffer(key,torch.as_tensor(value),persistent=False)
        rot,offset,diag=zip(*frames(),strict=True)
        fixed('rotation',torch.tensor(rot,dtype=torch.float32))
        fixed('offset',torch.tensor(offset,dtype=torch.long))
        fixed('order',self.offset[:,:9]@torch.tensor([1,3])+4)
        fixed('diag',torch.tensor(diag,dtype=torch.float32)[:,None])
        fixed('around',torch.tensor(RING,dtype=torch.long))
        fixed('pixel',torch.arange(SIDE*SIDE,dtype=torch.long))
        fixed('symbols',torch.cat([torch.zeros(1,7),torch.eye(7)],dim=0))
        fixed('boundary',torch.tensor([[2,1,2],[1,0,1],[2,1,2]]).reshape(-1))
        fixed('kernel_basis',F.one_hot(self.boundary,num_classes=3).float().T.contiguous())
        # Padding has zero memory; the actual 3x3 window still reports a wall beyond a border.
        fixed('rim_table',torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                                       [0.,0.,1.],[0.,0.,1.],[0.,0.,1.],[0.,0.,1.]]))
        self.channels=channels
        self.kernel = nn.Parameter(torch.empty(channels,9,3))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.normal_(self.kernel,0.,.11)
        self.keys=nn.Sequential(nn.Linear(20,24),nn.SiLU(),nn.Linear(24,4))
        self.fuse=nn.Sequential(nn.Linear(channels*10+77+48+16+4+2+1+20+15,hidden),
                                nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,1))

    def read(self, grid, geo):
        image,mask=self.features(grid,geo)
        g=geo.long()
        x,y,w,h=[g[:,i,None,None]for i in (0,1,4,5)]
        px=x+self.offset[None,:,:,0]
        py=y+self.offset[None,:,:,1]
        valid=(px>=0)&(py>=0)&(px<w)&(py<h)
        ind=(py*SIDE+px).clamp(0,SIDE*SIDE-1)
        n=grid.shape[0]
        selected=ind[:,:,:9].reshape(n,1,-1).expand(-1,self.channels,-1)
        near=image.flatten(2).gather(2,selected)
        near=near.reshape(n,self.channels,16,9).permute(0,2,3,1)*valid[:,:,:9,None]
        rim=grid.flatten(1).gather(1,ind[:,:,9:].reshape(n,-1)).reshape(n,16,16)
        rim=self.rim_table[rim.long()]*valid[:,:,9:,None]
        pooled=image.sum((2,3))/mask.sum((2,3)).clamp(min=1)
        return near.flatten(2),rim.flatten(2),pooled[:,None,:].expand(-1,16,-1)

    def context(self,grid,sites,g):
        # Summarize the existing memory around stations. A blank is outside
        # the canvas, an unknown cell is inside it. No alternate view queries.
        p=sites[:,:,None,:2].long()+self.around[None,None]
        x,y=p.unbind(3)
        ok=(x>=0)&(y>=0)&(x<g[:,None,None,4])&(y<g[:,None,None,5])
        idx=(y*SIDE+x).clamp(0,SIDE*SIDE-1)
        z=grid.flatten(1).gather(1,idx.flatten(1)).reshape_as(idx)
        c=z*ok
        return torch.stack((ok,c==1,c==2,c==3,c==5,c>=6),3).float().mean(2)

    def sites(self, g, sites, context):
        loc=sites[:,:,:2]-g[:,None,:2]
        present=sites[:,:,2]>0
        isf=sites[:,:,2]==1
        length=torch.where(isf,g[:,None,9],g[:,None,10])
        goal=g[:,None,2:4]
        # All geometry here is relative to the current position or B.
        d=loc.abs().amax(2)
        r=loc.square().sum(2).sqrt().clamp(min=1)
        gd=goal.abs().amax(2)
        gr=goal.square().sum(2).sqrt().clamp(min=1)
        between=(loc-goal).abs().amax(2)
        cosine=(loc*goal).sum(2)/(r*gr)
        data=torch.stack((isf.float(),(d==0).float(),(d==1).float(),1/(1+d),
                          d/32,between/32,gd.expand_as(d)/32,cosine,
                          (d+between-gd)/16,(d/(1+gd)).clamp(max=3),
                          length/32,(length-d).clamp(-8,8)/8,(length==d).float(),(d<=length).float()),2)
        # A null site gives zero on panels without stations. Padded sites never contribute.
        logits=self.keys(torch.cat((data,context),2))
        a=torch.cat([logits.masked_fill(~present[:,:,None],-1e4),torch.zeros_like(logits[:,:1])],1)
        alpha=a.softmax(1)[:,:-1]
        val=torch.cat([loc/r[:,:,None],loc.clamp(-1,1)],2)
        vectors=(alpha.transpose(1,2)@val).reshape(len(g),8,2)
        return vectors.reshape(len(g),1,-1,2)@self.rotation[None], alpha.sum(1)

    def forward(self,grid,geo,window,sites):
        n=len(grid)
        near,rim,pool=self.read(grid,geo)
        local=self.symbols[window.long()[:,self.order]]
        diag=self.diag[None].expand(n,-1,-1)
        # Input indices 2 and 8 are the two adjacent axial cells for a diagonal.
        # They are duplicated here for sharing the corner feature across directions.
        sides=torch.cat((local[:,:,2],local[:,:,8]),2)*diag
        g=geo.float()
        pos,goal,extent,prev=g[:,:2],g[:,2:4],g[:,4:6],g[:,6:8]
        sites_out,conf=self.sites(g,sites.float(),self.context(grid,sites,g))
        site_embed=torch.cat((sites_out.flatten(2),conf[:,None,:].expand(-1,16,-1)),2)
        r=goal.abs().amax(1,keepdim=True).clamp(min=1)
        center=(2*pos-extent+1)/(extent-1).clamp(min=1)
        unit=goal/goal.square().sum(1,keepdim=True).sqrt().clamp(min=1)
        last=prev/prev.square().sum(1,keepdim=True).sqrt().clamp(min=1)
        vectors=torch.stack((center,goal/32,goal/r,goal.sign(),goal.clamp(-3,3)/3,prev,unit,last),1)
        oriented=(vectors[:,None,:,:]@self.rotation[None]).flatten(2)
        size=(extent[:,None,None,:]@self.rotation.abs()[None]).squeeze(2)/64
        dr=g[:,9:11]
        distance=torch.cat((dr.clamp(min=0)/32,(dr>=0).float(),
                            1/(1+dr.clamp(min=0))*(dr>=0),(dr==0).float()),1)
        fixed=torch.cat((r/32,1/r,(r==1).float(),(r<=3).float(),g[:,8:9],(g[:,8:9]<0).float(),
                         prev.abs().sum(1,keepdim=True)/2,distance),1)
        head=torch.cat((near,pool,local.flatten(2),sides,rim,oriented,oriented[:,:,-4:].abs(),
                        size,diag,site_embed,fixed[:,None,:].expand(-1,16,-1)),2)
        return self.fuse(head).reshape(n,8,2).mean(2)
