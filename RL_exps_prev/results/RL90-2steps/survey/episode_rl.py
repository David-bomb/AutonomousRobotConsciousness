"""Policy improvement on independent train maps using repeated genuine end-to-end physical episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
os.environ.setdefault("RL90_FUSION_PATH","path-head.pt")
os.environ.setdefault("RL90_IMAGE_MODEL","spatial-hard.pt")
import numpy as np
import torch
from torch.nn import functional as F
from rollout_actor import PhysicalActor,Actor
from policy import HERE,ROOT,MOVES
from maze.environment import Environment,Status
from maze.grid import destination
from maze.levels import Level
from search import late

OUT=HERE/"terminal-rl"
@lru_cache(4096)
def finish_scores(view):
    return late().decide(view)

def drive(job):
    row,folder,weights,k,refresh=job
    dst=folder/(row["name"]+".npz");ledger=folder/(row["name"]+".json")
    if dst.exists() and ledger.exists():return
    torch.set_num_threads(1)
    level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    actor=model(weights);entries=[];features=[];masks=[];picked=[];episodes=[]
    for j in range(k):
        env=Environment(level,health_period=2);pair=(None,None)
        rng=np.random.default_rng(int(row["geometry"][:12],16)+17431*j+671*refresh)
        data=[];first=None;early_choices=0
        while env.status==Status.RUNNING:
            v=env.view
            scores=finish_scores(v)
            if scores is None:
                legal=np.array([destination(v.window,(1,1),m) is not None for m in MOVES])
                if legal.sum()==1:action=int(legal.argmax())
                else:
                    q,x,mask=actor.values(v,pair);action=int(q.argmax())
                    if mask.sum()>1:
                        if j>0 and early_choices<90 and rng.random()<(.70 if j%2 else .38):
                            candidates=np.flatnonzero(mask)
                            temperature=.12 if j%3==0 else .33 if j%3==1 else .65
                            p=np.exp(((q[candidates]-q[candidates].max())/temperature).clip(-8,0))
                            action=int(rng.choice(candidates,p=p/p.sum()))
                        if early_choices<90:
                            features.append(x.astype("f2"));masks.append(mask);picked.append(action);episodes.append(j)
                        early_choices+=1
            else:
                if first is None:first=env.steps
                action=int(scores.argmax())
            data.append(action);pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[action])
        entries.append(dict(outcome=env.status.name,steps=env.steps,first=first,refuels=env.refuels,repairs=env.repairs,
                            actions=bytes(data).hex(),choices=early_choices))
    ledger.write_text(json.dumps(dict(id=row["name"],geometry=row["geometry"],episodes=entries),separators=(",",":")),encoding="utf8")
    np.savez_compressed(dst,x=np.array(features),mask=np.array(masks),a=np.array(picked,"i1"),ep=np.array(episodes,"i1"))

@lru_cache(1)
def model(path):return PhysicalActor(path)

def collect(args):
    source=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    rows=[json.loads(s) for s in source.read_bytes().splitlines()]
    # Do not cross from fitting into the separately registered selection hundreds.
    if args.start<8400 or (args.start<9200 and args.start+args.maps>9000):
        raise ValueError("Invalid terminal-training slice")
    indices=[args.start+100*(i//100)+25*(i%4)+(i%100)//4 for i in range(args.maps)]
    assert max(indices)<len(rows) and not any(9000<=i<9200 for i in indices)
    selected=[rows[i] for i in indices]
    folder=OUT/args.tag;folder.mkdir(parents=True,exist_ok=True)
    weight=HERE/args.parent if args.parent else None
    registered=dict(maps=[r["name"] for r in selected],training_sha256=sha256(source.read_bytes()).hexdigest(),
                    parent=sha256(weight.read_bytes()).hexdigest() if weight else None,k=args.k,nonce=args.nonce,
                    departure=os.environ.get("RL90_DEPARTURE","v2"))
    plan=folder/"registration.json"
    if plan.is_file():assert json.loads(plan.read_bytes())==registered
    else:plan.write_text(json.dumps(registered,indent=2),encoding="utf8")
    jobs=[(r,folder,weight,args.k,args.nonce) for r in selected if not (folder/(r["name"]+".npz")).exists()]
    with (ProcessPoolExecutor(args.workers) if args.workers>1 else nullcontext(None)) as pool:
        for n,_ in enumerate(pool.map(drive,jobs) if pool else map(drive,jobs),1):
            if n%10==0:print(n,flush=True)
    records=[json.loads((folder/(r["name"]+".json")).read_bytes()) for r in selected]
    stat=dict(maps=len(records),trips=len(records)*args.k,
              physical_steps=sum(x["steps"] for r in records for x in r["episodes"]),
              wins=[sum(r["episodes"][j]["outcome"]=="SUCCESS" for r in records) for j in range(args.k)],
              discordant=sum(len({e["outcome"]=="SUCCESS" for e in r["episodes"]})>1 for r in records))
    (folder/"summary.json").write_text(json.dumps(stat,indent=2),encoding="utf8");print(stat)

def fit(args):
    xs=[];masks=[];actions=[];adv=[];all_weights=[];rows=0
    for tag in args.train_tags:
        fold=OUT/tag;reg=json.loads((fold/"registration.json").read_bytes())
        for key in reg["maps"]:
            logs=json.loads((fold/(key+".json")).read_bytes())["episodes"]
            reward=np.array([float(e["outcome"]=="SUCCESS")+.06*(e["first"] is not None)+.025*(e["refuels"]>0) for e in logs])
            with np.load(fold/(key+".npz")) as batch:
                if not len(batch["x"]):continue
                ep=batch["ep"];a=reward-reward.mean()
                # Keep same-map comparison and allocate comparable total weight to each trajectory.
                length=np.bincount(ep,minlength=len(logs)).clip(1)
                xs.append(batch["x"]);masks.append(batch["mask"]);actions.append(batch["a"])
                adv.append(a[ep]);all_weights.append(1/np.sqrt(length[ep]));rows+=1
    torch.manual_seed(7519);torch.set_num_threads(1)
    x=torch.from_numpy(np.concatenate(xs)).float();m=torch.from_numpy(np.concatenate(masks)).bool()
    action=torch.from_numpy(np.concatenate(actions)).long();advantage=torch.from_numpy(np.concatenate(adv)).float()
    weight=torch.from_numpy(np.concatenate(all_weights)).float()
    net=Actor(x.shape[-1]);parent=PhysicalActor(HERE/args.parent) if args.parent else None
    if parent:net.load_state_dict(parent.net.state_dict())
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.008)
    ids=torch.where(advantage.abs()>.2)[0]
    if not len(ids):raise ValueError("No discordant terminal reward")
    for i in range(args.steps):
        idx=torch.cat([ids[torch.randint(len(ids),(112,))],torch.randint(len(x),(80,))])
        xx=x[idx];mask=m[idx];q=net(xx,mask);baseq=xx[:,:,0].masked_fill(~mask,-1.e6)
        pred=(q/.34).log_softmax(1);p0=(baseq/.34).softmax(1)
        logp=pred.gather(1,action[idx,None]).squeeze(1).clamp_min(-8.)
        # A fitted contrast between above/below average full returns within the same maze.
        pg=-(weight[idx]*advantage[idx]*logp).mean()
        kl=(p0*((baseq/.34).log_softmax(1)-pred)).sum(1).mean()
        loss=pg+.12*kl
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    dst=HERE/args.output;torch.save(dict(dim=x.shape[-1],state=net.state_dict()),dst)
    meta=dict(training_tags=args.train_tags,maps=rows,decision_examples=len(x),terminal_contrasts=len(ids),
              steps=args.steps,seed=7519,weights_sha256=sha256(dst.read_bytes()).hexdigest())
    dst.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf8");print(meta)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);p.add_argument("--tag",default="pilot")
    p.add_argument("--parent");p.add_argument("--start",type=int,default=8400);p.add_argument("--maps",type=int,default=120)
    p.add_argument("--k",type=int,default=5);p.add_argument("--nonce",type=int,default=1);p.add_argument("--workers",type=int,default=1)
    p.add_argument("--steps",type=int,default=400);p.add_argument("--train-tags",nargs="+",default=["pilot"])
    p.add_argument("--output",default="episode-actor.pt");args=p.parse_args();globals()[args.action](args)
