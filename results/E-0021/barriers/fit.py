"""Train-only teacher for H01, then native on-policy H02 reward updates."""
from collections import Counter,defaultdict
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from policy_impl import HERE, MOVES, OFFSETS, BlindView, Policy, edges
from run import TARGET, bank, environment, evaluate, gpu, restore, sha, trip, write
from maze.environment import Status


def groups():
    g = defaultdict(list)
    for row in bank("train")+bank("extra"):
        g[row["family"]].append(row)
    return g


def teach(row,net,rng):
    # All privileged geometry is local to this train-only label generator.
    env = environment(row)
    agent = Policy(net)
    h,w = len(row["grid"]),len(row["grid"][0])
    cells = np.frombuffer("".join(row["grid"]).encode("ascii"),np.uint8)
    open_cell = cells!=ord("#")
    s,e,i,j = edges(h,w)
    ok = open_cell[s] & open_cell[e] & open_cell[i] & open_cell[j]
    graph = csr_matrix((np.ones(int(ok.sum()),np.uint8),(s[ok],e[ok])),shape=(h*w,h*w))
    goal = env.level.goal[1]*w+env.level.goal[0]
    types = [[goal],np.flatnonzero(cells==ord("F")),np.flatnonzero(cells==ord("R"))]
    fields = [dijkstra(graph,unweighted=True,indices=targets,min_only=True)
              if len(targets) else np.full(h*w,np.inf) for targets in types]
    stations = np.r_[types[1],types[2]].astype(int)
    start = env.position[1]*w+env.position[0]
    stations = stations[stations!=start]
    via = int(rng.choice(stations)) if len(stations) else goal
    field_via = dijkstra(graph,unweighted=True,indices=via) if via!=goal else fields[0]
    records = []
    statuses = Counter()
    while env.status is Status.RUNNING and env.steps<100:
        view = BlindView.observe(env.view)
        pos = view.position[1]*w+view.position[0]
        if pos==via:
            via=goal
            field_via=fields[0]
        legal = np.array([view.window[1+dy][1+dx]!="#" and view.window[1][1+dx]!="#"
                          and view.window[1+dy][1]!="#" for dx,dy in OFFSETS])
        dest = np.where(legal,pos+OFFSETS[:,1]*w+OFFSETS[:,0],pos)
        if env.steps % 4 == 0:
            b,x,r,style,kind,old = agent.inputs(view)
            field = fields[kind]
            label = legal & (field[dest]+1 == field[pos])
            statuses["snapshots"]+=1
            if style and label.any():
                records.append((b,x,r,label,env.steps,kind))
                statuses["active_labelled"]+=1
                statuses["initial_correct"]+=int(label[np.argmax(b+r)])
                statuses["base_correct"]+=int(label[old])
        route = np.flatnonzero(legal & (field_via[dest]+1==field_via[pos]))
        if not len(route):
            break
        env.step(MOVES[int(rng.choice(route))])
    return records,dict(statuses)


def tensors(items):
    return [torch.from_numpy(np.stack(arr)).cuda() for arr in zip(*items)]


def imitation(out):
    net=restore(HERE/"runs/H00/initial.pt")
    rng=np.random.default_rng(21132)
    torch.manual_seed(21132)
    data = groups()
    examples = []
    for family in sorted(data):
        for _ in range(60 if family in TARGET else 10):
            row=data[family][int(rng.integers(len(data[family])))]
            records,stats=teach(row,net,rng)
            write(out,"teacher.jsonl",dict(name=row["name"],family=family,**stats))
            examples.extend(rec[:4] for rec in records)
    if not examples:
        raise RuntimeError("no supervised observations")
    arrays=[np.stack(a) for a in zip(*examples)]
    np.savez_compressed(out/"train-examples.npz",base=arrays[0],x=arrays[1],rule=arrays[2],labels=arrays[3])
    base,x,rule,labels = [torch.from_numpy(a).cuda() for a in arrays]
    net.mix.cuda()
    optimizer=torch.optim.Adam(net.mix.parameters(),lr=.006)
    for epoch in range(1,17):
        order=rng.permutation(len(examples))
        total=0.
        for start in range(0,len(order),128):
            ids=torch.from_numpy(order[start:start+128]).cuda()
            logits=net(base[ids],x[ids],rule[ids])
            logp=logits.log_softmax(-1)
            loss=-logp.masked_fill(~labels[ids],-torch.inf).logsumexp(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total+=float(loss.detach())*len(ids)
        write(out,"epochs.jsonl",dict(epoch=epoch,examples=len(examples),loss=total/len(examples),**gpu()))
    torch.save(net.state_dict(),out/"imitation.pt")
    evaluate(out,"imitation",restore(out/"imitation.pt"))


def reinforce(out):
    source=HERE/"runs/H01/imitation.pt"
    net=restore(source)
    net.mix.cuda()
    torch.manual_seed(21133)
    rng=np.random.default_rng(21133)
    optimizer=torch.optim.Adam(net.mix.parameters(),lr=.003)
    data=groups()
    others=sorted(set(data)-set(TARGET))
    fixed=[]
    best=None
    for step in range(1,13):
        before=[p.detach().clone() for p in net.mix.parameters()]
        families=["baffles"]*3+["terraces"]*3+rng.choice(others,4,replace=False).tolist()
        optimizer.zero_grad(set_to_none=True)
        for family in families:
            row=data[family][int(rng.integers(len(data[family])))]
            result,choices=trip(row,net,rng=rng)
            write(out,"train.jsonl",dict(update=step,reward=result["success"],**result))
            if step==1 and choices:
                fixed.extend([c[:3] for c in choices[::max(1,len(choices)//24)][:24]])
            for start in range(0,len(choices),128):
                b,x,r,a=tensors(choices[start:start+128])
                logits=net(b,x,r)/.7
                selected=logits.log_softmax(-1).gather(1,a.long()[:,None]).sum()
                (-(result["success"]-.5)*selected/10).backward()
        if not fixed:
            raise RuntimeError("no active observation in first RL update")
        b,x,r=tensors(fixed)
        old=net(b,x,r).detach()
        grad=float(torch.nn.utils.clip_grad_norm_(net.mix.parameters(),2.))
        optimizer.step()
        with torch.no_grad():
            new=net(b,x,r)
            shifts=[float((p-q).abs().max()) for p,q in zip(net.mix.parameters(),before)]
            delta=float((new-old).abs().max())
            flips=int((new.argmax(-1)!=old.argmax(-1)).sum())
        write(out,"updates.jsonl",dict(update=step,grad=grad,weight=max(shifts),logit=delta,
                                      flips=flips,panel=len(fixed),**gpu()))
        print("RL",step,grad,delta,flips,flush=True)
        if step==1 and (grad<=0 or max(shifts)<=0 or delta<=0):
            raise RuntimeError("first CUDA update failed return-dependent test")
        if step in (4,8,12):
            path=out/f"rl-{step:02}.pt"
            torch.save(net.state_dict(),path)
            score=evaluate(out,f"rl-{step:02}",restore(path))
            rank=(score["success"],score["target"])
            if best is None or rank>best:
                best=rank
                (out/"frozen.pt").write_bytes(path.read_bytes())
                (out/"selected.json").write_text(json.dumps(dict(update=step,rank=rank,
                    weights=sha(path),start=sha(source))),encoding="utf-8")

