"""Выбор индивидуальной станции и физического хода по одному BlindView."""
import numpy as np
import torch
from torch import nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from direction_base import PhysicalNet, task_geometry
from route_base import RouteEncoder
from policy import BlindView, MOVES, OFFSETS, edges


SITE_DIM = 36


def routes(initial, matrix, kind, seen):
    """Лучшая из прямых и двухсервисных цепочек для каждого первого пункта."""
    n = len(kind)
    a,b = np.nonzero((kind[:,None] != kind[None,:]) & (kind[:,None] != 0) & (kind[None,:] != 0))
    first = np.r_[np.arange(n),a]
    second = np.r_[np.zeros(n,int),b]
    initial_leg = initial[first]
    middle = matrix[first,second]
    total = initial_leg + middle + matrix[second,0]
    delays = [np.where(kind[first]==k,initial_leg,
                       np.where(kind[second]==k,initial_leg+middle,total)) for k in (1,2)]
    cost = total+1.65*((1.-seen[1])*delays[0]+(1.-seen[2])*delays[1])
    order = np.argsort(cost,kind="stable")
    _,offset = np.unique(first[order],return_index=True)
    best = order[offset]
    return cost[best],total[best],delays[0][best],delays[1][best],second[best]


def known_status(view, seen):
    used = seen.copy()
    for k,reading in enumerate((view.fuel_distance,view.repair_distance),1):
        if reading is None or reading==0:
            used[k]=1.
    if view.moved and view.last_move is not None:
        x,y=view.position
        dx,dy=view.last_move.value
        prev=view.memory[y-dy][x-dx]
        if prev in "FR":
            used[1+"FR".index(prev)]=1.
    return used


def guard(view,branches,base):
    default=base.argmax(1)
    legal=base>-999
    feasible=legal & (branches[:,:,7]>.5)
    px,py=view.position
    h,w=len(view.memory),len(view.memory[0])
    reveal=np.zeros(8,bool)
    for i,(dx,dy) in enumerate(OFFSETS):
        nx,ny=px+dx,py+dy
        reveal[i]=any("?" in row[max(0,nx-1):min(w,nx+2)]
                      for row in view.memory[max(0,ny-1):min(h,ny+2)])
    rows=np.arange(len(base))
    default_ok=feasible[rows,default]
    keep=feasible & (reveal[None,:] | ~default_ok[:,None])
    keep[rows,default] |= default_ok | ~keep.any(1)
    return np.where(keep,base,-10000.).astype(np.float32)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.legacy=PhysicalNet()
        self.legacy.requires_grad_(False)
        self.site=nn.Sequential(nn.Linear(SITE_DIM,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.nearest=nn.Linear(64,1)
        self.rank=nn.Linear(65,1)
        self.turn=nn.Sequential(nn.Linear(58+64,64),nn.ReLU(),nn.Linear(64,1))
        for layer in (self.nearest,self.rank,self.turn[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("gain",torch.tensor(1.))

    def forward(self,site,branch,base_t,base_a,kinds,near0):
        h=self.site(site)
        nearest=near0+self.nearest(h).squeeze(-1)
        prob=torch.zeros_like(nearest)
        for k in (1,2):
            mask=(kinds==k) & (near0>-999)
            prob=prob+nearest.masked_fill(~mask,-10000.).softmax(-1)*mask
        v=self.rank(torch.cat([h,prob.unsqueeze(-1)],-1)).squeeze(-1)
        point=base_t+self.gain*6.*torch.tanh(v/6.)
        h_expand=h.unsqueeze(-2).expand(*branch.shape[:-1],64)
        a=self.turn(torch.cat([branch,h_expand],-1)).squeeze(-1)
        return point,base_a+self.gain*2.*torch.tanh(a/2.),nearest


class Encoder:
    def __init__(self,legacy):
        self.legacy=legacy
        self.route=RouteEncoder()

    @torch.no_grad()
    def __call__(self,view):
        if type(view) is not BlindView:
            raise TypeError("expected BlindView")
        x,y=view.position
        h,w=len(view.memory),len(view.memory[0])
        pos=y*w+x
        goal=(y+view.dy)*w+x+view.dx
        f,p,point_ids=self.route.encode(view)
        scoring=torch.from_numpy(p)+self.legacy.planner.adjust(torch.from_numpy(f)).squeeze(-1)
        a0,k0=np.unravel_index(scoring.argmax().item(),scoring.shape)
        t0=int(point_ids[a0,k0])
        branch,prior,sites,kind=task_geometry(view)
        dist,known,_,_,evidence,_,_=self.route.geometry(view.memory,goal)
        used=known_status(view,evidence)
        c=np.frombuffer("".join(view.memory).encode("ascii"),np.uint8)
        walls=c==ord("#")
        s,e,s1,s2=edges(h,w)
        ok=~(walls[s]|walls[e]|walls[s1]|walls[s2])
        graph=csr_matrix((np.ones(int(ok.sum()),dtype=np.uint8),(s[ok],e[ok])),shape=(h*w,h*w))
        low=np.minimum(10000.,dijkstra(graph,indices=pos,unweighted=True)[sites])
        initial=dist[:,pos]
        upper=known[:,pos]
        matrix=dist[:,sites]
        cost,total,d1,d2,second=routes(initial,matrix,kind,used)
        active=(sites!=pos)
        for k,r in enumerate((view.fuel_distance,view.repair_distance),1):
            if r is None:
                active &= kind!=k
        r_by_kind=np.array([-1,(-1 if view.fuel_distance is None else view.fuel_distance),
                            (-1 if view.repair_distance is None else view.repair_distance)])
        rd=r_by_kind[kind]
        possible=(kind!=0)&(low<=rd)&(upper>=rd)
        cert=(kind!=0)&(upper==rd)
        near0=np.full(len(sites),-10000.,np.float32)
        in_type=np.zeros(len(sites))
        nearest_est=np.zeros(len(sites))
        group_size=np.zeros(len(sites))
        feasible_count=np.zeros(len(sites))
        for k in (0,1,2):
            mask=kind==k
            if not mask.any():
                continue
            cmp=mask&active
            in_type[mask]=cost[mask]-(cost[cmp].min() if cmp.any() else cost[mask].min())
            nearest_est[mask]=initial[mask]-initial[mask].min()
            group_size[mask]=mask.sum()
            match=mask&possible
            feasible_count[mask]=match.sum()
            if match.any():
                near0[match]=-.25*(initial[match]-initial[match].min())+cert[match]
        prior_t=-.18*np.minimum(100.,np.maximum(0.,cost-cost[active].min()))-.75
        prior_t[t0]=0.
        prior_t[~active]=-10000.
        raw=scoring[:,k0].numpy()
        last=view.last_move.value if view.last_move is not None else (0,0)
        backwards=bool(view.moved)&np.all(OFFSETS==-np.asarray(last),axis=1)
        base_a=prior-.12*backwards
        base_a[t0]=np.where(prior[t0]<-999.,-10000.,np.maximum(-4.,raw-raw.max()))
        base_a=guard(view,branch,base_a)
        # Для точного совпадения исходной головы сохраняем тот же размер одного вызова, что G05.
        legacy_logits=self.legacy(torch.from_numpy(branch),torch.from_numpy(base_a)).numpy()
        legacy_logits[t0]=self.legacy(torch.from_numpy(branch[t0]),torch.from_numpy(base_a[t0])).numpy()
        sx,sy=sites%w,sites//w
        def log(v):
            return np.log1p(np.clip(v,0,500))/5.
        dr=np.maximum(abs(sx-x),abs(sy-y))
        gd=np.maximum(abs(sx-goal%w),abs(sy-goal//w))
        fields=[kind==0,kind==1,kind==2,sites==sites[t0],kind==k0,active,used[1],used[2],
                group_size/10,feasible_count/10,possible,cert,log(rd),log(low),log(initial),log(upper),
                np.clip(low-rd,-50,50)/20,np.clip(initial-rd,-50,50)/20,
                np.clip(upper-initial,0,80)/30,log(matrix[:,0]),log(total),log(cost),
                np.clip(in_type,0,100)/30,np.clip(cost-cost[active].min(),0,100)/30,
                np.clip(nearest_est,0,60)/20,log(d1),log(d2),second!=0,log(dr),log(gd),
                abs(sx-x)/w,abs(sy-y)/h,branch[:,:,7].sum(1)/8,
                np.count_nonzero(c==ord("?"))/len(c),float(np.mean(walls)),log(initial[0])]
        site=np.stack(np.broadcast_arrays(*fields),axis=-1).astype(np.float32)
        assert site.shape==(len(sites),SITE_DIM)
        inputs=(site,branch,prior_t.astype(np.float32),legacy_logits,kind,near0)
        bad=np.flatnonzero((kind!=0)&(rd>=0)&(upper<rd))
        inconsistent=[(int(sites[i]),float(upper[i]),int(rd[i])) for i in bad]
        return inputs,(sites,t0,used,inconsistent)


class Policy:
    def __init__(self,net):
        self.net=net
        self.encoder=Encoder(net.legacy)

    @torch.inference_mode()
    def __call__(self,view):
        features,_=self.encoder(view)
        p,a,_=self.net(*(torch.from_numpy(z) for z in features))
        return MOVES[int(a[p.argmax()].argmax())]


def load_policy(weights_path):
    net=Model()
    net.load_state_dict(torch.load(weights_path,weights_only=True,map_location="cpu"))
    return Policy(net.eval())
