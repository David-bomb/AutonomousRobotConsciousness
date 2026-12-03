"""Witness station scores from public cell memory, current sensors and the last actual F/R readings."""
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import sys
for setting in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[setting]="1"
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
RUN=DIP/"results/RL90-2steps"
BASE=RUN/"wave9"
MARG=RUN/"margins/arrival-margin"
sys.path[:0]=[str(MARG),str(BASE),str(DIP)]
import arrival_policy as margin
import first_combined as wave9
import numpy as np
import torch
from torch import nn
MOVES=margin.MOVES
SIDE=19
RAD=SIDE//2
SCALAR=36
MOV=np.asarray([m.value for m in MOVES],np.int32)
GX,GY=np.meshgrid(np.arange(-RAD,RAD+1),np.arange(-RAD,RAD+1))
OFF=np.stack([GX,GY],-1).reshape(-1,2)
TRANSFORMS=[]
for swap in (False,True):
    for sx in (-1,1):
        for sy in (-1,1):
            t=np.array([[0,sx],[sy,0]] if swap else [[sx,0],[0,sy]],np.int32)
            # Physical offsets map into the canonical panorama by right multiplication.
            inverse=OFF@t.T
            perm=[next(i for i,u in enumerate(MOV) if np.array_equal(u,m@t)) for m in MOV]
            TRANSFORMS.append((t,inverse,np.array(perm,np.int64)))
LOOK=np.zeros(256,np.uint8);LOOK[ord("?")]=0;LOOK[ord("#")]=1
for ch in ".AFRB":LOOK[ord(ch)]=2


@lru_cache(1)
def parent():
    return wave9.load((BASE/"selection.json").read_bytes()).solver


@lru_cache(8192)
def reference(v,pair):return parent().scores(v,pair)


@lru_cache(512)
def layout(memory):
    a=np.frombuffer("".join(memory).encode(),np.uint8).reshape(len(memory),len(memory[0]))
    loc=np.asarray([(x,y) for ch in "FR" for y,x in zip(*np.nonzero(a==ord(ch)))],dtype=np.int32)
    return LOOK[a],loc


@lru_cache(2048)
def features(v,pair):
    board,sites=layout(v.memory);h,w=board.shape
    p=np.asarray(v.position,np.int32);goal=p+[v.dx,v.dy]
    now=np.array([v.fuel_distance,v.repair_distance])
    old=np.array([n if z is None else z for z,n in zip(pair,now)])
    move=np.array(v.last_move.value if v.moved else (0,0),np.int32)
    pictures=np.empty((4,SIDE,SIDE),np.uint8);scalars=[];perms=[]
    for j,site in enumerate(sites):
        delta=site-p
        # One D4 orientation per named target; map action outputs back to the simulator order.
        t,inverse,perm=next(vv for vv in TRANSFORMS if (lambda z:z[0]>=z[1]>=0)(delta@vv[0]))
        points=p+inverse;ix,iy=points.T
        inside=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
        data=np.full(len(points),3,np.uint8);data[inside]=board[iy[inside],ix[inside]]
        kind=j//2;other=1-kind
        targets=[site,sites[j^1],*sorted(sites[2*other:2*other+2],key=lambda q:(np.abs(q-site).sum(),np.abs(q-p).sum())),goal]
        for code,target in enumerate(targets,4):
            xx,yy=(target-p)@t+RAD
            if 0<=xx<SIDE and 0<=yy<SIDE:data[yy*SIDE+xx]=code
        pictures[j]=data.reshape(SIDE,SIDE);perms.append(perm)
        vectors=np.array([(q-p)@t for q in targets]).flatten()/35
        distances=[np.max(np.abs(targets[i]-targets[k]))/40 for i,k in ((0,1),(0,2),(0,3),(0,4),(1,4),(2,4),(3,4))]
        center=np.array([(w-1)/2,(h-1)/2]);edge=(p-center)@t/20
        stock=[v.fuel/55,v.health/45,now[kind]/40,now[other]/40,
            (old[kind]-now[kind]),(old[other]-now[other]),(v.fuel-now[0])/25,(2*v.health-1-now[1])/25]
        scalars.append([*vectors,*distances,*edge,*stock,*(move@t),float(kind),float(v.last_move is None),
                        w/40,h/40,np.mean(board!=0),float(pair[0] is None),float(np.abs(delta).max())/35])
    x,m=margin.observation(v,pair)
    z=np.asarray(scalars,np.float32)
    assert z.shape==(4,SCALAR)
    return pictures,z,np.asarray(perms,np.int64),x[:,:4],m


class Stations(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(9,5)
        self.visual=nn.Sequential(nn.Conv2d(5,12,3,2,1),nn.SiLU(),nn.Conv2d(12,20,3,2,1),nn.SiLU(),
            nn.Conv2d(20,24,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(24*3*3,40),nn.SiLU())
        self.landmark=nn.Sequential(nn.Linear(40+SCALAR,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.edge=nn.Sequential(nn.Linear(54+8,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.site=nn.Sequential(nn.Linear(48+32,48),nn.LayerNorm(48),nn.SiLU())
        self.role=nn.Sequential(nn.Linear(48*4+17,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,2))
        self.direction=nn.Sequential(nn.Linear(32+48*2,56),nn.LayerNorm(56),nn.SiLU(),nn.Linear(56,3))
        self.common=nn.Sequential(nn.Linear(32*2+48*2,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,10))
        self.register_buffer("directions",torch.eye(8))
        self.register_buffer("offsets",torch.from_numpy(MOV.astype(np.float32)))

    def forward(self,im,sc,perm,x,mask):
        b=len(x)
        patch=self.embedding(im.reshape(-1,SIDE,SIDE).long()).permute(0,3,1,2)
        landmark=self.landmark(torch.cat([self.visual(patch).reshape(b,4,40),sc],-1))
        e=self.edge(torch.cat([x,self.directions[perm.transpose(1,2)]],-1))
        s=self.site(torch.cat([landmark,e.masked_fill(~mask[:,:,None,None],-1e3).amax(1)],-1))
        f=s[:,:2,None,:].expand(-1,-1,2,-1);r=s[:,None,2:,:].expand(-1,2,-1,-1)
        local=sc[:,:,:2]
        physical=torch.stack([(local*self.offsets[perm[:,:,a]]).sum(-1) for a in (1,2)],-1)
        ff=physical[:,:2,None,:];rr=physical[:,None,2:,:]
        diff=ff-rr
        # Pair identity is explicit: compare the proposed F and R to the alternative of each type.
        dist=diff.abs().amax(-1);taxi=diff.abs().sum(-1)
        native=x.amax(1)
        def broadcast_f(z):return z[:,:2,None].expand(-1,-1,2)
        def broadcast_r(z):return z[:,None,2:].expand(-1,2,-1)
        op=native[:,:,19];weighted=native[:,:,22];known=native[:,:,25]
        fuel=sc[:,0,19,None,None]*55;health=sc[:,0,20,None,None]*45
        big=torch.maximum(fuel,health)/35;small=torch.minimum(fuel,health)/35
        pair_inputs=torch.stack([dist,taxi,dist-dist.flip(1),dist-dist.flip(2),broadcast_f(op),broadcast_r(op),
            broadcast_f(weighted),broadcast_r(weighted),broadcast_f(known),broadcast_r(known),
            broadcast_f(op)+dist-big,broadcast_r(op)+dist-big,broadcast_f(op)-small,broadcast_r(op)-small,
            broadcast_f(native[:,:,39]),broadcast_r(native[:,:,39]),(ff*rr).sum(-1)],-1)
        role=self.role(torch.cat([f,r,abs(f-r),f*r,pair_inputs],-1)).permute(0,3,1,2)
        # Only the actual initial reading certifies the original generator order.
        start=sc[:,0,30]>.5;rtype=(fuel[:,0,0]>health[:,0,0]).long()
        order_ok=(torch.arange(2,device=x.device)[None,:]==rtype[:,None])|~start[:,None]
        role=role.masked_fill(~order_ok[:,:,None,None],-1000.).reshape(b,8)
        context=s.amax(1,keepdim=True).expand(-1,4,-1)
        sg=torch.cat([s,context],-1)[:,None].expand(-1,8,-1,-1)
        direction=self.direction(torch.cat([e,sg],-1))
        common=self.common(torch.cat([e[:,:,:2].amax(2),e[:,:,2:].amax(2),
                s[:,:2].amax(1)[:,None].expand(-1,8,-1),s[:,2:].amax(1)[:,None].expand(-1,8,-1)],-1))
        return role,direction,common


@torch.inference_mode()
def predict(net,v,pair):
    im,sc,perm,x,m=features(v,pair)
    tensors=[torch.from_numpy(z[None]) for z in (im,sc,perm,x,m)]
    role,d,c=net(*tensors)
    role=role[0].softmax(-1).reshape(2,2,2).numpy()
    move=d[0].softmax(-1).numpy()
    nearest=c[0,:,:6].reshape(8,2,3).softmax(-1).numpy()
    generic=c[0,:,6:].sigmoid().numpy()
    return role,move,nearest,generic,m


def adjust(v,pair,output,cfg):
    source,power,threshold,fuel_bias,urgency,specific,order_weight=cfg
    role,move,nearest,generic,mask=output
    base=reference(v,pair);own=int(base.argmax())
    true_f=role.sum((0,2));true_r=role.sum((0,1))
    per_site=move[:,:,0]-.2*move[:,:,2]
    learned_near=nearest[:,:,0]-.2*nearest[:,:,2]
    near=.52*learned_near+.48*margin.previous.image().gradients(v,pair)
    sf=per_site[:,:2]@true_f;sr=per_site[:,2:]@true_r
    if source=="nearest": guide=near
    else:guide=near+specific*np.column_stack([sf-learned_near[:,0],sr-learned_near[:,1]])
    # Common physical head may prefer the generator's second F under the new repair period.
    fsl=v.fuel-v.fuel_distance;rsl=2*v.health-1-v.repair_distance
    physical=generic[mask,1].max()-generic[mask,2].max()
    evidence=fuel_bias+(rsl-fsl)/max(6.,urgency)+2.6*physical+order_weight*(2*float(role[0].sum())-1)
    fuel=1/(1+np.exp(-np.clip(evidence,-12,12)))
    rank=guide[:,0]*fuel+guide[:,1]*(1-fuel)+.66*generic[:,0]+.34*generic[:,3]
    valid=mask.copy()
    proven=margin.previous.admissible(v,pair)[:,1].astype(bool)&mask
    if proven.any():valid=proven
    rank[~valid]=-100.
    if rank[valid].max()-rank[own]<threshold:return base
    center=np.clip((base-base[own])/max(.4,float(base[mask].std())),-5,0)
    return np.where(valid,center+power*(rank-rank[own]),-1e8)


class Controller:
    def __init__(self,net,cfg):
        self.net=net;self.cfg=cfg;self.previous=(None,None)

    def scores(self,v):
        pair=self.previous if v.last_move is not None else (None,None)
        self.previous=(v.fuel_distance,v.repair_distance)
        if not margin.previous.active(v):return reference(v,pair)
        return adjust(v,pair,predict(self.net,v,pair),self.cfg)

    def choose(self,v):
        return MOVES[int(self.scores(v).argmax())]


def load(weights):
    pack=torch.load(BytesIO(weights),weights_only=True,map_location="cpu")
    net=Stations();net.load_state_dict(pack["state"]);net.requires_grad_(False).eval()
    return Controller(net,pack["config"])
