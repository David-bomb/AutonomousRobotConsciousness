"""Один RL-loss на метод, CUDA. GRPO сравнивает четыре заезда с одного старта."""
import math
import torch
from torch.nn import functional as F
from learning import Learner
from runtime import encode,tensors

TEMPERATURE=.25
GROUP=4


class PolicyLearner(Learner):
    def logits(self,states):
        return self.net(*tensors(states))/TEMPERATURE

    @torch.no_grad()
    def actions(self,states):
        logp=self.logits(states).log_softmax(1)
        a=logp.exp().multinomial(1)
        return a[:,0].tolist(),logp.gather(1,a)[:,0].tolist()

    def actor_loss(self,part):
        states,act,old,adv,weight=zip(*part)
        logp=self.logits(states).log_softmax(1)
        current=logp.gather(1,torch.tensor(act,device="cuda")[:,None])[:,0]
        advantage=torch.tensor(adv,dtype=torch.float32,device="cuda")
        if self.method=="reinforce":
            objective=current*advantage
        else:
            ratio=(current-torch.tensor(old,device="cuda")).exp()
            objective=torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage)
        return -(objective*torch.tensor(weight,device="cuda")).mean()

    def fit(self,rows,epochs):
        size=self.cfg["batch"]
        for _ in range(epochs):
            self.rng.shuffle(rows)
            if self.method=="reinforce":
                self.optim.zero_grad(set_to_none=True)
                total_loss=0.
            for i in range(0,len(rows),size):
                part=rows[i:i+size]
                if self.method!="reinforce":
                    self.optim.zero_grad(set_to_none=True)
                loss=self.actor_loss(part)
                if self.method=="reinforce":
                    loss=loss*(len(part)/len(rows))
                loss.backward()
                if self.method!="reinforce":
                    self.grad()
                    self.last_loss=float(loss.detach())
                else:
                    total_loss+=float(loss.detach())
            if self.method=="reinforce":
                self.grad()
                self.last_loss=total_loss

    def learn(self,paths):
        assert self.method in ("ppo","reinforce")
        rows=[]
        for path in paths:
            ret=0.
            for r in reversed(path):
                ret=r[2]+.97*ret
                rows.append((r[0],r[1],r[6],ret-self.baseline,1.))
        mean=sum(r[3] for r in rows)/len(rows)
        self.baseline+=mean
        self.fit(rows,3 if self.method=="ppo" else 1)

    def learn_groups(self,groups):
        rows=[]
        for paths in groups:
            rewards=[sum(r[2] for r in path) for path in paths]
            avg=sum(rewards)/GROUP
            std=math.sqrt(sum((r-avg)**2 for r in rewards)/GROUP)
            for reward,path in zip(rewards,paths):
                advantage=(reward-avg)/(std+1e-4)
                rows.extend((r[0],r[1],r[6],advantage,1./len(path)) for r in path)
        # Equal trajectory weight across the batch, including all-zero-advantage groups.
        scale=len(rows)/(len(groups)*GROUP)
        self.fit([(s,a,p,v,w*scale) for s,a,p,v,w in rows],2)


class FreshQ(Learner):
    def loss(self,part,baseline=0.,scale=1.):
        states,actions,rewards,nxt,done,*_=zip(*part)
        scores=self.net(*tensors(states))
        with torch.no_grad():
            bootstrap=self.net(*tensors(nxt)).amax(1)
            terminal=torch.tensor(done,device="cuda")
            targets=torch.tensor(rewards,dtype=torch.float32,device="cuda")+.97*(~terminal)*bootstrap
        return F.smooth_l1_loss(scores.gather(1,torch.tensor(actions,device="cuda")[:,None])[:,0],targets)


def make_learner(cfg,weights):
    learner=(FreshQ if cfg["method"]=="q" else PolicyLearner)(cfg)
    learner.net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
    return learner


def group_wave(learner,deck,wanted,ride_type):
    records=[]
    finished_groups=[]
    used=0
    while used<wanted:
        maps=[deck.draw(used) for _ in range(8)]
        groups=[[[] for _ in range(GROUP)] for r in maps]
        start=learner.commands
        active=[(ride_type(r),path,start+i,j) for i,(r,group) in enumerate(zip(maps,groups))
                for j,path in enumerate(group)]
        while active:
            states=[encode(ride.view()) for ride,_,_,_ in active]
            actions,logs=learner.actions(states)
            keep=[]
            for (ride,path,group_id,member),state,a,logp in zip(active,states,actions,logs):
                reward,done=ride.step(a)
                path.append((state,a,reward,None,done,None,logp))
                if done:
                    row=ride.record()
                    row.update(grpo_group=group_id,grpo_member=member)
                    records.append(row)
                else:
                    keep.append((ride,path,group_id,member))
            used+=len(active)
            learner.commands+=len(active)
            active=keep
        finished_groups.extend(groups)
    learner.learn_groups(finished_groups)
    return records
