"""Четыре независимых одноцелевых обновления по шагам штатной среды."""
import argparse
import copy
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from episodes import HERE, Ride, digest, load_rows, summary, write_json
from policy_impl import Navigator, batch, encode

METHODS = ("q","sarsa","ppo","reinforce")
LANES = 32
BATCH = 48


def inputs(states):
    return batch(states, "cuda")


def freeze(net, path):
    torch.save({"encoder":net.encoder,"state":{k:v.detach().cpu() for k,v in net.state_dict().items()}},path)


def save_records(file, records):
    for record in records:
        file.write(json.dumps(record,separators=(",",":"))+"\n")
    file.flush()


@torch.no_grad()
def play_dev(net, rows, out, tag, reward):
    net.eval()
    records = []
    with (out/f"{tag}-dev.jsonl").open("x", encoding="utf-8") as file:
        for i in range(0,len(rows),LANES):
            rides = [Ride(row,reward) for row in rows[i:i+LANES]]
            while rides:
                scores = net(*inputs([encode(ride.view()) for ride in rides]))
                actions = scores.argmax(1).tolist()
                pending = []
                for action,ride in zip(actions,rides):
                    _,done = ride.step(action)
                    if done:
                        record = ride.record()
                        save_records(file, [record])
                        records.append(record)
                    else:
                        pending.append(ride)
                rides = pending
    net.train()
    return summary(records)


class Learner:
    def __init__(self,method,encoder,seed):
        self.method = method
        self.net = Navigator(encoder).cuda()
        self.target = copy.deepcopy(self.net).eval() if method=="q" else None
        self.optim = torch.optim.Adam(self.net.parameters(), lr=.0003)
        self.replay = deque(maxlen=24576)
        self.rng = random.Random(seed+1)
        self.baseline = 0.
        self.updates = 0
        self.last_loss = 0.
        self.draws = 0

    @torch.no_grad()
    def choose(self, states, epsilon):
        scores = self.net(*inputs(states))
        if self.method in ("q","sarsa"):
            best = scores.argmax(1).tolist()
            return [self.rng.randrange(8) if self.rng.random()<epsilon else a for a in best], [0.]*len(states)
        logp = scores.log_softmax(1)
        actions = logp.exp().multinomial(1)
        return actions[:,0].tolist(), logp.gather(1,actions)[:,0].tolist()

    def update(self, transitions, baseline, scale):
        states,actions,rewards,next_states,dones,next_actions,old_log,returns = zip(*transitions)
        actions = torch.tensor(actions,device="cuda")
        def vector(values):
            return torch.tensor(values,dtype=torch.float32,device="cuda")
        output = self.net(*inputs(states))
        if self.method in ("sarsa","q"):
            with torch.no_grad():
                if self.method=="q":
                    next_q = self.target(*inputs(next_states)).amax(1)
                else:
                    choices = torch.tensor(next_actions,device="cuda").unsqueeze(1)
                    next_q = self.net(*inputs(next_states)).gather(1,choices)[:,0]
                target = vector(rewards) + (1.-vector(dones))*next_q
            loss = F.smooth_l1_loss(output.gather(1,actions[:,None])[:,0], target)
        else:
            logp = output.log_softmax(1).gather(1,actions[:,None])[:,0]
            advantage = (vector(returns)-baseline)/scale
            if self.method=="ppo":
                ratio = (logp-vector(old_log)).exp()
                loss = -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            else:
                loss = -(logp*advantage).mean()
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
        self.optim.step()
        self.updates += 1
        self.last_loss = float(loss.detach())
        if self.method=="q" and self.updates%128==0:
            self.target.load_state_dict(self.net.state_dict())

    def learn(self, trajectories):
        flat = [item for path in trajectories for item in path]
        if not flat:
            return
        if self.method=="q":
            self.replay.extend(flat)
            source = list(self.replay)
            for _ in range(max(1,len(flat)//32)):
                self.update(self.rng.sample(source,min(BATCH,len(source))),0.,1.)
        else:
            returns = np.asarray([t[-1] for t in flat])
            scale = max(.01,float(returns.std()))
            old_baseline = self.baseline
            self.baseline = float(returns.mean())
            epochs = 3 if self.method=="ppo" else 1
            if self.method=="reinforce":
                # Один градиент на всю on-policy партию; мини-батчи ограничивают память GPU.
                self.optim.zero_grad(set_to_none=True)
                total_loss = 0.
                for i in range(0,len(flat),BATCH):
                    part = flat[i:i+BATCH]
                    states,acts,_,_,_,_,_,ret = zip(*part)
                    logits = self.net(*inputs(states)).log_softmax(1)
                    actions = torch.tensor(acts,device="cuda")[:,None]
                    adv = (torch.tensor(ret,device="cuda",dtype=torch.float32)-old_baseline)/scale
                    loss = -(logits.gather(1,actions)[:,0]*adv).sum()/len(flat)
                    loss.backward()
                    total_loss += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
                self.optim.step()
                self.updates += 1
                self.last_loss = total_loss
                return
            for _ in range(epochs):
                self.rng.shuffle(flat)
                for i in range(0,len(flat),BATCH):
                    self.update(flat[i:i+BATCH],old_baseline,scale)


def collect(learner, rows, reward, remaining, epsilon):
    rides = [Ride(row,reward) for row in rows]
    paths = [[] for _ in rides]
    states = [encode(ride.view()) for ride in rides]
    active = list(range(len(rides)))
    records, used = [],0
    while active and used<remaining:
        active = active[:remaining-used]
        actions, logs = learner.choose([states[i] for i in active],epsilon)
        keep = []
        for i,action,logp in zip(active,actions,logs):
            ride = rides[i]
            r,done = ride.step(action)
            nxt = encode(ride.view())
            paths[i].append([states[i],action,r,nxt,done,0,logp,0.])
            states[i] = nxt
            used += 1
            if done:
                records.append(ride.record())
            else:
                keep.append(i)
        active = keep
    usable = []
    for path in paths:
        if not path:
            continue
        for current,nxt in zip(path,path[1:]):
            current[5] = nxt[1]
        if path[-1][4]:
            g = 0.
            for t in reversed(path):
                g += t[2]
                t[-1] = g
        elif learner.method in ("ppo","reinforce"):
            continue
        elif learner.method=="sarsa":
            path.pop()
        usable.append(path)
    partial = [r.record() for r in rides if r.env.status.name=="RUNNING" and r.env.steps]
    return usable,records,partial,used


def publish_result(out,result,binding):
    # A visible final result is also the receipt. No post-exit write by the parent.
    if binding is not None:
        tags=[point["tag"] for point in result["checkpoints"]]
        if set(tags)!=binding["weights"].keys() or len(tags)!=len(binding["weights"]):
            raise ValueError("Incomplete checkpoint binding")
        result=dict(result,binding=binding)
    write_json(out/"result.json",result)


def train(args):
    out = HERE/"runs"/args.run
    out.mkdir(parents=True,exist_ok=False)
    registration=HERE/"registrations"/(args.run+".json")
    registered=digest(registration) if not args.pilot and registration.exists() else None
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    trainbank = {r["name"]:r for r in load_rows("train")}
    split_path = HERE/"runs/C94-BASE/subsets.json"
    members = json.loads(split_path.read_bytes())["splits"][str(args.size)]
    dev = load_rows("dev")
    if args.pilot:
        dev = dev[:8]
    order = random.Random(args.seed+2)
    queue = deque()
    learner = Learner(args.method,args.encoder,args.seed)
    freeze(learner.net,out/"initial.pt")
    initial = [p.detach().clone() for p in learner.net.parameters()]
    config = dict(vars(args), members=members,subset_manifest=digest(split_path),cuda=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__),learning_rate=.0003, batch=BATCH,lanes=LANES,
                  code={p:digest(HERE/p) for p in ("train.py","policy_impl.py","episodes.py")},
                  initial_hash=digest(out/"initial.pt"))
    write_json(out/"config.json",config)
    binding=dict(registration=registered,config=digest(out/"config.json"),weights={}) if registered else None
    start = time.monotonic()
    initial_score = play_dev(learner.net,dev,out,"initial",args.reward)
    write_json(out/"initial-dev.json",initial_score)
    used = 0
    all_records, checkpoints = [],[]
    clock = time.monotonic()
    boundaries = [args.budget] if args.pilot else [args.budget//2,args.budget]
    with (out/"episodes.jsonl").open("x",encoding="utf-8") as episodes, (out/"partial.jsonl").open("x",encoding="utf-8") as cuts:
        for boundary in boundaries:
            while used < boundary:
                while len(queue)<LANES:
                    names = members.copy()
                    order.shuffle(names)
                    queue.extend(names)
                selected = [trainbank[queue.popleft()] for _ in range(min(LANES,boundary-used))]
                eps = max(.15, .95-.8*used/(.8*args.budget))
                paths,records,partial,commands = collect(learner,selected,args.reward,boundary-used,eps)
                learner.learn(paths)
                all_records.extend(records)
                save_records(episodes,records)
                save_records(cuts,partial)
                used += commands
                write_json(out/"progress.json",dict(steps=used,episodes=len(all_records),updates=learner.updates,
                           unique=len({r["name"] for r in all_records}),successes=sum(r["success"] for r in all_records),
                           seconds=time.monotonic()-clock,loss=learner.last_loss))
            tag = f"step-{used}"
            freeze(learner.net,out/(tag+".pt"))
            if binding is not None:
                binding["weights"][tag]=digest(out/(tag+".pt"))
            score = play_dev(learner.net,dev,out,tag,args.reward)
            checkpoints.append(dict(tag=tag,step=used,dev=score,train=summary(all_records)))
            write_json(out/"checkpoints.json",checkpoints)
    changes = [float((old-p.detach()).abs().max()) for old,p in zip(initial,learner.net.parameters())]
    assert max(changes)>0 and changes[-1]>0 and learner.updates>0
    best = max(checkpoints,key=lambda c:(c["dev"]["successes"],c["dev"]["coverage"],-c["dev"]["bump_rate"]))
    result = dict(steps=used,updates=learner.updates,initial_dev=initial_score,checkpoints=checkpoints,
                  selected=best["tag"],max_weight_change=max(changes),output_bias_change=changes[-1],
                  seconds=time.monotonic()-start,train=summary(all_records))
    publish_result(out,result,binding)
    print(args.run,used,learner.updates,best["dev"]["successes"],"dev /",len(dev),result["seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True)
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--budget",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--reward",default="base",choices=("base","half","late","curve"))
    p.add_argument("--encoder",default="cnn",choices=("cnn","pool"))
    p.add_argument("--pilot",action="store_true")
    train(p.parse_args())

