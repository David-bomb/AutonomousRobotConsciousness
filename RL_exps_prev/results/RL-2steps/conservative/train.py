"""Cold training of the archived conservative architecture under period-two wear."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from types import FunctionType
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch
from torch.nn import functional as F
from maze.environment import Environment, Status
from maze.interface import Move

def archived(part):
    return import_module("results.E-0016." + part)

data = archived("data")
sequence = archived("sequence.model")
adapter = archived("prev-two.adapter")
cautious = archived("prev-two.cautious_policy")
common = archived("prev-two.common")
cuda_setting = os.environ.get("CUDA_VISIBLE_DEVICES")
terminal = archived("prev-two.terminal")
# The archived CPU rollout module sets this at import. Fit stages use an available GPU.
if cuda_setting is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_setting
teacher_module = import_module("results.RL-2steps.shared.teacher")
MOVES = tuple(Move)
OUT = Path(__file__).resolve().parent
SEED = common.SEED
POOL = 2


def save_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def freeze(path, tensor):
    temp = path.with_suffix(".pt.tmp")
    torch.save(tensor, temp)
    temp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def startup():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)


def chosen_rows():
    all_train = data.rows(data.OUT/"data/train.jsonl")
    mission = [r for tier in ("H1","H2","H3","H4") for r in [r for r in all_train if r["tier"]==tier][:150]]
    return mission, common.group("clean"), common.group("deviate")


def collect_example(job):
    kind, row = job
    path = OUT/"features"/kind/(row["name"]+".npz")
    if path.exists():
        return
    level = data.level(row)
    env = Environment(level, health_period=2)
    teacher = teacher_module.Teacher(level)
    prior = np.load(OUT/"prior.npy").tobytes()
    rng = np.random.default_rng(int(row["geometry"][:12],16))
    fields = {}
    previous = (None,None)
    actions = []
    while env.status == Status.RUNNING:
        view = env.view
        scores = teacher.scores(env)
        viable = scores < teacher_module.INF
        if not viable.any():
            raise ValueError(("teacher stranded",row["name"],env.steps))
        best = viable & (scores==scores.min())
        action = int(rng.choice(np.flatnonzero(best)))
        if kind == "deviate" and env.steps < 45 and viable.sum()>1 and rng.random()<.22:
            action = int(rng.choice(np.flatnonzero(viable)))
        cap = 32 if kind == "mission" else 85
        take = (env.steps < 6 or env.steps % (3 if kind=="mission" else 2)==0)
        if take and len(fields.get("x",[])) < cap:
            x, legal = sequence.encode(view, prior)
            grad = teacher.gradients(env)
            slack = np.array([view.fuel-view.fuel_distance,2*view.health-env.steps%2-view.repair_distance])
            if view.health < view.fuel:
                grad, slack = grad[:,::-1], slack[::-1]
            item = dict(x=x.astype("f2"), legal=legal, grad=grad.copy(), viable=viable, best=best,
                        slack=slack.astype("i2"))
            if kind != "mission":
                past, poss = adapter.memory_fields(view, previous, legal)
                missing, abounds = adapter.memory_fields(view, (None,None), legal)
                item.update(past=past.astype("f2"), poss=poss, missing=missing.astype("f2"), abounds=abounds,
                            dxdy=np.array([view.dx,view.dy],np.float32)/50)
            for k,v in item.items():
                fields.setdefault(k,[]).append(v)
        previous = view.fuel_distance, view.repair_distance
        env.step(MOVES[action])
        actions.append(action)
    assert env.status == Status.SUCCESS
    fields["actions"] = np.array(actions,"u1")
    fields["geometry"] = np.asarray(row["geometry"])
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **fields)
    tmp.replace(path)


def prep():
    all_train = data.rows(data.OUT/"data/train.jsonl")
    prior=archived("priors").fit_prior(all_train)
    np.save(OUT/"prior.npy",prior)
    groups = chosen_rows()
    with ProcessPoolExecutor(POOL, initializer=startup) as workers:
        for kind,rows in zip(("mission","clean","deviate"), groups,strict=True):
            (OUT/"features"/kind).mkdir(exist_ok=True,parents=True)
            jobs = ((kind,r) for r in rows)
            for i,_ in enumerate(workers.map(collect_example,jobs),1):
                if i%50==0:print(kind,i,len(rows),flush=True)


def arrays(kinds):
    groups=chosen_rows()
    result={}
    for kind in kinds:
        rows=groups[("mission","clean","deviate").index(kind)]
        for r in rows:
            with np.load(OUT/"features"/kind/(r["name"]+".npz")) as z:
                assert str(z["geometry"])==r["geometry"]
                for k in z:
                    if k not in ("actions","geometry"):
                        result.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in result.items()}


def batch(d,ids,device):
    return {k:torch.from_numpy(v[ids]).to(device=device) for k,v in d.items()}


def policy_loss(logits, target):
    return -logits.log_softmax(1).masked_fill(~target,-1e6).logsumexp(1).mean()


def mission():
    startup()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = arrays(["mission"])
    torch.manual_seed(1611)
    net = sequence.SequenceNet("plain").to(device)
    net.wall_prior.copy_(torch.from_numpy(np.load(OUT/"prior.npy")))
    rng=np.random.default_rng(1611)
    opt=torch.optim.AdamW(net.parameters(), lr=.0006)
    losses=[]
    for epoch in range(8):
        for ids in np.array_split(rng.permutation(len(d["x"])), max(1,(len(d["x"])+127)//128)):
            b=batch(d,ids,device)
            legal=b["legal"]
            logits,g=net.heads(b["x"].float(),legal)
            sensor=F.cross_entropy(g[legal].reshape(-1,3),b["grad"][legal].long().reshape(-1))
            loss=policy_loss(logits,b["best"])+1.5*sensor
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        losses.append(float(loss.detach()))
        print("cold mission epoch",epoch+1,losses[-1],flush=True)
    freeze(OUT/"mission-supervised.pt",{k:v.cpu() for k,v in net.state_dict().items()})
    original = archived("sequence.train").paired_rl
    # Give the archival update a dedicated environment factory without changing its module.
    factory = lambda level: Environment(level, health_period=2)
    paired_update = FunctionType(original.__code__, dict(original.__globals__, Environment=factory),
                                 original.__name__, original.__defaults__, original.__closure__)
    rl_stats = paired_update(net, chosen_rows()[0], rng, 6)
    freeze(OUT/"mission.pt",net.cpu().state_dict())
    save_json(OUT/"mission.json",dict(maps=600,samples=len(d["x"]),epochs=8,loss=losses,terminal_groups=6,
              terminal_results=rl_stats,supervised_sha256=digest(OUT/"mission-supervised.pt"),
              sha256=digest(OUT/"mission.pt"),seed=1611,shuffle_seed=1611,prior=digest(OUT/"prior.npy")))


def prev():
    startup()
    dev="cuda" if torch.cuda.is_available() else "cpu"
    d=arrays(["clean","deviate"])
    net=adapter.PrevNet("plain").to(dev)
    net.base.load_state_dict(torch.load(OUT/"mission.pt",weights_only=True))
    x=d.pop("x"); chunks=[];gchunks=[]
    for lo in range(0,len(x),128):
        sl=slice(lo,lo+128)
        feat=x[sl].astype("f4")
        legal=d["legal"][sl]
        with torch.no_grad():
            q,g=net.base.heads(torch.from_numpy(feat).to(dev),torch.from_numpy(legal).to(dev))
        q=q.cpu().numpy()
        old=(q-q.max(1,keepdims=True)).clip(-40,0)
        g=g.cpu().numpy(); g-=g.max(-1,keepdims=True)
        sites=feat[:,:,:110].reshape(len(feat),8,5,22)
        dxdy=np.broadcast_to(d["dxdy"][sl,None,:],(len(feat),8,2))
        core=np.concatenate((old[:,:,None],feat[:,:,255:],sites[:,:,:,[0,1,2,3,4,6,7]].reshape(len(feat),8,-1),
                            feat[:,:,110:120],dxdy),-1)
        core[~legal]=0
        chunks.append(core.astype("f2"));gchunks.append(g.astype("f2"))
    del x
    d["core"]=np.concatenate(chunks);d["g"]=np.concatenate(gchunks)
    rng=np.random.default_rng(SEED)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.00072)
    losses=[]
    danger=np.flatnonzero(((~d["viable"])&d["legal"]).any(1))
    tight=np.flatnonzero(d["slack"].min(1)<=3)
    for step in range(1500):
        ids=np.concatenate([rng.integers(len(d["best"]),size=64),rng.choice(danger,32),rng.choice(tight,32)])
        b=batch(d,ids,dev)
        drop=torch.as_tensor(rng.random(len(ids))<.12,device=dev)[:,None,None,None]
        past=torch.where(drop,b["missing"],b["past"]).float();poss=torch.where(drop,b["abounds"],b["poss"])
        legal=b["legal"];z,sign,risk=net.heads(b["core"].float(),b["g"].float(),past,poss,legal)
        # Predict the true distance change only among directions consistent with observed evidence.
        y=b["grad"].long()
        ls=F.cross_entropy(sign[legal].reshape(-1,3),y[legal].reshape(-1))
        loss=ls if step<250 else policy_loss(z,b["best"])+.55*F.binary_cross_entropy_with_logits(risk[legal],
                                      b["viable"][legal].float())+1.2*ls
        if not torch.isfinite(loss):raise ValueError(("PrevNet loss",step))
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        if step%100==99:losses.append(float(loss.detach()))
    freeze(OUT/"supervised.pt",net.cpu().state_dict())
    save_json(OUT/"supervised.json",dict(samples=len(d["best"]),maps=256,steps=1500,sign_only=250,
          seed=SEED,mission=digest(OUT/"mission.pt"),weight=digest(OUT/"supervised.pt"),loss=losses))


def init_rl():
    startup()
    net=adapter.PrevNet("plain")
    net.load_state_dict(torch.load(OUT/"supervised.pt",weights_only=True))
    terminal.NET=net.eval().requires_grad_(False)


def physical_pair(job):
    row,mix,seed=job
    env=Environment(data.level(row),health_period=2)
    cache={};a,_=terminal.rollout(env,mix,cache)
    env.reset();rng=np.random.default_rng(seed)
    b,traj=terminal.rollout(env,mix,cache,rng)
    adv=int(b["win"])-int(a["win"])
    sample=[] if adv==0 else [(*traj[j],adv) for j in rng.choice(len(traj),96,replace=True)]
    return row["name"],a,b,sample


def physical_population(job):
    row,opts=job
    env=Environment(data.level(row),health_period=2)
    cache={};results=[]
    for w in opts:
        env.reset()
        results.append(terminal.rollout(env,w,cache)[0])
    return row["name"],results


def terminal_fit():
    init_rl()
    net=terminal.NET;net.mix.requires_grad_(True)
    start=net.mix.detach().numpy().copy()
    rng=np.random.default_rng(SEED+71)
    source=common.group("terminal")
    rows=[source[i] for i in rng.permutation(len(source))]
    # Reuse historical terminal optimizer and selection, supplying only period-two environments.
    terminal.paired=physical_pair
    terminal.population=physical_population
    with ProcessPoolExecutor(POOL,initializer=init_rl) as pool:
        grad=terminal.teach_mix(pool,net,rows[:48],rng)
        centre=net.mix.detach().numpy().copy()
        opts=[start,centre]
        for i in range(14):
            w=centre.copy()
            w[:2]=[rng.uniform(.55,1.2),rng.uniform(.25,1.15)]
            for k,(lo,hi) in enumerate(((1,12),(-1,7),(1,16),(1,13),(0,6),(-.5,2),(-1,9)),2):
                w[k]+=rng.uniform(lo,hi)
            opts.append(w)
        first,score=terminal.evaluate_population(pool,rows[48:72],opts)
        top=sorted(range(len(opts)),key=lambda j:-score[j])[:4]
        inds=sorted(set([0,1,*top]))
        last,second=terminal.evaluate_population(pool,rows[72:120],[opts[i] for i in inds])
    i=inds[max(range(len(inds)),key=lambda j:(second[j],score[inds[j]],-inds[j]))]
    net.mix.data.copy_(torch.from_numpy(opts[i]))
    freeze(OUT/"early.pt",net.state_dict())
    save_json(OUT/"terminal.json",dict(seed=SEED+71,parent=digest(OUT/"supervised.pt"),
             weights=[x.tolist() for x in opts],gradient=grad,first=first,first_scores=score,
             finalists=inds,second=last,second_scores=second,chosen=i,weight=digest(OUT/"early.pt")))


def init_correction():
    global EARLY
    startup();EARLY=adapter.PrevNet("plain")
    EARLY.load_state_dict(torch.load(OUT/"early.pt",weights_only=True))
    EARLY.eval().requires_grad_(False)


def correction_prefix(row):
    path=OUT/"prefix"/(row["name"]+".npz")
    if path.exists():
        return
    env=Environment(data.level(row),health_period=2)
    teacher=teacher_module.Teacher(env.level)
    previous=(None,None);events=[];actions=[];seen=set()
    while env.status==Status.RUNNING and not cautious.complete(env.view.memory):
        v=env.view
        base=cautious.base_parts(EARLY,v,previous)
        q,legal=base[:2];action=own=int(q.argmax())
        k,slack=cautious.urgency(v)
        if legal.sum()>1 and 0<=slack<=2 and (v,previous) not in seen:
            seen.add((v,previous))
            scores=teacher.scores(env); viable=scores<teacher_module.INF
            if viable.any() and not viable[own]:action=int(scores.argmin())
            x,gate=cautious.design(v,previous,cautious.evidence(v,previous),base)
            if gate:
                signs=teacher.gradients(env)[:,[k,1-k]].astype("int64")
                best=viable&(signs[:,0]==np.where(viable,signs[:,0],6).min())
                events.append((x.astype("f2"),legal,own,viable,signs,best,int(row["tier"][1])))
        actions.append(action); previous=v.fuel_distance,v.repair_distance
        env.step(MOVES[action])
    result=dict(name=row["name"],geometry=row["geometry"],actions=np.asarray(actions,"u1"),outcome=env.status.name)
    if events:
        result.update(dict(zip(("x","legal","own","viable","sign","best","tier"),map(np.asarray,zip(*events)),strict=True)))
    temp=path.with_suffix(".tmp.npz");np.savez_compressed(temp,**result);temp.replace(path)


def correction():
    bank=archived("prev-two.cautious_bank").bank("fit")
    (OUT/"prefix").mkdir(exist_ok=True)
    with ProcessPoolExecutor(POOL,initializer=init_correction) as pool:
        for i,_ in enumerate(pool.map(correction_prefix,bank),1):
            if i%50==0:print("correction prefixes",i,flush=True)
    fields={}
    for row in bank:
        with np.load(OUT/"prefix"/(row["name"]+".npz")) as a:
            for k in ("x","legal","own","viable","sign","best","tier"):
                if k in a:fields.setdefault(k,[]).append(a[k])
    d={k:np.concatenate(v) for k,v in fields.items()}
    n=len(d["own"]);bad=(~d["viable"][np.arange(n),d["own"]])&d["viable"].any(1)
    danger=(~d["viable"]&d["legal"]).any(1)
    groups=[np.flatnonzero(g) for g in (bad,(~bad)&danger&d["viable"].any(1),d["viable"].any(1),d["tier"]>=3)]
    assert all(map(len,groups)),list(map(len,groups))
    startup();torch.manual_seed(SEED+612)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    net=cautious.Correction(d["x"].shape[-1]).to(dev)
    rng=np.random.default_rng(SEED+614)
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.008)
    losses=[]
    for step in range(1000):
        ids=np.concatenate([rng.choice(g,count) for g,count in zip(groups,(24,40,40,24))])
        b=batch(d,ids,dev);legal=b["legal"];viable=b["viable"]
        z=net(b["x"].float(),legal,b["own"])
        lv=F.binary_cross_entropy_with_logits(z[:,:,0][legal],viable[legal].float())
        lb=F.binary_cross_entropy_with_logits(z[:,:,1][legal],b["best"][legal].float())
        ls=F.cross_entropy(z[:,:,2:].reshape(len(ids),8,2,3)[legal].reshape(-1,3),b["sign"][legal].reshape(-1))
        risk=z[:,:,0];pair=viable[:,:,None]&((~viable)&legal)[:,None,:]
        rank=F.softplus(1-risk[:,:,None]+risk[:,None,:])[pair].mean()
        loss=lv+.45*lb+.8*ls+.5*rank
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
        if step%100==99:losses.append(float(loss.detach()))
    freeze(OUT/"correction.pt",dict(dim=d["x"].shape[-1],state=net.cpu().state_dict()))
    save_json(OUT/"correction.json",dict(maps=len(bank),samples=n,groups=list(map(len,groups)),loss=losses,steps=1000,
             seed=SEED+612,early=digest(OUT/"early.pt"),weights=digest(OUT/"correction.pt")))


def package():
    late=OUT.parent/"shared/late.pt"
    correction=torch.load(OUT/"correction.pt",weights_only=True)
    pack=dict(format="cautious-prev-two-v1",early=torch.load(OUT/"early.pt",weights_only=True),
              late=torch.load(late,weights_only=True),correction=correction["state"],dim=correction["dim"],threshold=.9)
    freeze(OUT/"model.pt",pack)
    cautious.load((OUT/"model.pt").read_bytes()).reset()
    save_json(OUT/"frozen.json",dict(threshold=.9,weight=digest(OUT/"model.pt"),early=digest(OUT/"early.pt"),
                    correction=digest(OUT/"correction.pt"),late=digest(late),adapter="results.E-0016.prev-two.cautious_policy.load"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    stages={"prep":prep,"mission":mission,"prev":prev,"terminal":terminal_fit,"correction":correction,"package":package}
    parser.add_argument("stages",nargs="+",choices=list(stages))
    for stage in parser.parse_args().stages:
        print("stage",stage,flush=True)
        stages[stage]()
