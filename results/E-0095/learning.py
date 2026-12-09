"""Один скалярный loss. Каждая партия опытов состоит из законченных поездок."""
import copy
import random
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F
from common import SEED
from runtime import Navigator, tensors

LANES=32
ROLLOUT=1024
WARMUP=512
FREQUENCY=32

def configurations():
    rows=[]
    for lr,bs,capacity,sync,epsilon in product((.0003,.0001),(48,96),(24576,65536),
                                                (128,512),((.5,.1),(1.,.05))):
        for schedule in ("adaptive","mixed"):
            rows.append(dict(method="dqn",schedule=schedule,lr=lr,batch=bs,capacity=capacity,
                             sync=sync,epsilon=list(epsilon)))
    for method in ("q","sarsa","ppo","reinforce"):
        for lr,schedule in product((.0003,.0001),("adaptive","mixed")):
            rows.append(dict(method=method,schedule=schedule,lr=lr,batch=48,epsilon=[.5,.1]))
    for idx,row in enumerate(rows,1):
        row.update(id=f"C95-{idx:03}",block="baseline" if idx==1 else row["method"],seed=SEED)
    return rows

class Learner:
    def __init__(self,cfg):
        self.cfg=cfg
        self.method=cfg["method"]
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        self.net=Navigator().cuda()
        self.target=copy.deepcopy(self.net).eval() if self.method=="dqn" else None
        self.optim=torch.optim.Adam(self.net.parameters(),lr=cfg["lr"])
        self.rng=random.Random(SEED+1)
        self.replay=[]
        self.cursor=self.updates=self.commands=self.credit=0
        self.baseline=self.last_loss=0.

    @torch.no_grad()
    def actions(self,states):
        output=self.net(*tensors(states))
        if self.method in ("ppo","reinforce"):
            logp=output.log_softmax(1)
            act=logp.exp().multinomial(1)
            return act[:,0].tolist(),logp.gather(1,act)[:,0].tolist()
        start,end=self.cfg["epsilon"]
        actions=output.argmax(1).tolist()
        for j in range(len(actions)):
            eps=start+(end-start)*min(1,(self.commands+j)/131072)
            if self.rng.random()<eps:
                actions[j]=self.rng.randrange(8)
        return actions,[0.]*len(actions)

    def grad(self):
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
        self.optim.step()
        self.updates+=1
        if self.target is not None and self.updates%self.cfg["sync"]==0:
            self.target.load_state_dict(self.net.state_dict())

    def loss(self,part,baseline=0.,scale=1.):
        states,act,reward,nxt,done,following,oldlog,returns=zip(*part)
        def vector(values):
            return torch.tensor(values,dtype=torch.float32,device="cuda")
        actions=torch.tensor(act,device="cuda")[:,None]
        out=self.net(*tensors(states))
        if self.method in ("dqn","q","sarsa"):
            with torch.no_grad():
                other=self.target if self.target is not None else self.net
                values=other(*tensors(nxt))
                if self.method=="sarsa":
                    choices=torch.tensor(following,device="cuda")[:,None]
                    bootstrap=values.gather(1,choices)[:,0]
                else:
                    bootstrap=values.amax(1)
                target=vector(reward)+(1.-vector(done))*bootstrap
            return F.smooth_l1_loss(out.gather(1,actions)[:,0],target)
        logp=out.log_softmax(1).gather(1,actions)[:,0]
        advantage=(vector(returns)-baseline)/scale
        if self.method=="reinforce":
            return -(logp*advantage).mean()
        ratio=(logp-vector(oldlog)).exp()
        return -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()

    def update(self,part,base=0.,scale=1.):
        self.optim.zero_grad(set_to_none=True)
        loss=self.loss(part,base,scale)
        loss.backward()
        self.grad()
        self.last_loss=float(loss.detach())

    def learn(self,paths):
        flat=[]
        for path in paths:
            assert path[-1][4]
            future_return=0.
            future_action=0
            for transition in reversed(path):
                future_return+=transition[2]
                transition[5:6]=[future_action]
                transition[7]=future_return
                future_action=transition[1]
            flat.extend(path)
        bs=self.cfg["batch"]
        if self.method=="dqn":
            before=len(self.replay)
            capacity=self.cfg["capacity"]
            for row in flat:
                if len(self.replay)<capacity:
                    self.replay.append(row)
                else:
                    self.replay[self.cursor]=row
                self.cursor=(self.cursor+1)%capacity
            self.credit+=max(0,len(flat)-max(0,WARMUP-before))
            for _ in range(self.credit//FREQUENCY):
                self.update(self.rng.sample(self.replay,bs))
            self.credit%=FREQUENCY
            return
        returns=np.array([row[7] for row in flat])
        base,scale=self.baseline,max(.01,float(returns.std()))
        self.baseline=float(returns.mean())
        if self.method=="reinforce":
            self.optim.zero_grad(set_to_none=True)
            total=torch.zeros((),device="cuda")
            for pos in range(0,len(flat),bs):
                part=flat[pos:pos+bs]
                loss=self.loss(part,base,scale)*(len(part)/len(flat))
                loss.backward()
                total+=loss.detach()
            self.grad()
            self.last_loss=float(total)
        else:
            for _ in range(3 if self.method=="ppo" else 1):
                self.rng.shuffle(flat)
                for pos in range(0,len(flat),bs):
                    self.update(flat[pos:pos+bs],base,scale)
