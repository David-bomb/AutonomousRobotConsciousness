"""Registered MX00–MX05. Only the T00 training bank and the fixed E-0018 dev bank."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import traceback

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector,vector_to_parameters
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import Actor,BlindView,Frozen,HERE,MOVES,R,ROOT,Selector,WEIGHTS,sha
from maze.environment import Environment,Status
from maze.levels import Level
sys.path.remove(str(HERE))
sys.path.insert(0,str(HERE))

RUNS=HERE/"runs"
BANKS={"train":(R/"E-0020/train-extra/train.jsonl","def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
       "dev":(R/"E-0018/data/dev.jsonl","c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}
PHASES=("MX00","MX01","MX02P","MX02T","MX03","MX04","MX05")
LIMIT=int(.6*1024**3)


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def log(out,name,data):
    with (out/name).open("a",encoding="utf-8") as f:
        f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")


def bank(split):
    path,expected=BANKS[split]
    if sha(path)!=expected:
        raise ValueError(f"{split} hash mismatch")
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def environment(row):
    return Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])))


def setup_worker(split):
    global MODELS, BANK
    torch.set_num_threads(1)
    MODELS=Frozen()
    BANK={r["name"]:r for r in bank(split)}


def worker(task):
    names,values,mode,collect,tags=task
    net=Selector()
    vector_to_parameters(torch.from_numpy(values),net.parameters())
    logs,panel=[],[]
    for name in names:
        row=BANK[name]
        actor=Actor(net,MODELS,mode=mode)
        env=environment(row)
        actual,original,assignments=[],[],[]
        local_panel=[]
        while env.status is Status.RUNNING:
            view=BlindView.observe(env.view)
            a,b,k=actor.decision(view)
            if collect and len(local_panel)<8:
                # All proposals are saved only in the pilot diagnostic panel.
                commands=[actor.move(e,view) for e in range(4)]
                if len(set(commands))>1:
                    local_panel.append((name,env.steps,actor.features(view),commands))
            actual.append(str(a))
            original.append(str(b))
            assignments.append(str(k))
            env.step(MOVES[a])
            if not env.moved:
                raise RuntimeError(f"Illegal move on {name}")
        success=int(env.status is Status.SUCCESS)
        logs.append(dict(**tags,name=name,family=row["family"],success=success,status=env.status.name,
                         steps=env.steps,refuels=env.refuels,repairs=env.repairs,moves="".join(actual),
                         base_moves="".join(original),experts="".join(assignments),reward=success-.0005*min(env.steps,150)))
        panel.extend(local_panel)
    return logs,panel


def summary(rows):
    return dict(n=len(rows),success=sum(r["success"] for r in rows),
                successful_steps=sum(r["steps"] for r in rows if r["success"]),
                reasons=dict(Counter(r["status"] for r in rows)),
                families={f:sum(r["success"] for r in rows if r["family"]==f) for f in sorted({r["family"] for r in rows})})


def evaluate(out,phase,net,pool):
    choices={"MX00":"base","MX01":"full","MX03":"full","MX04":"force","MX05":"no_c"}
    vec=parameters_to_vector(net.parameters()).detach().numpy()
    tasks=[([case["name"]],vec,choices[phase],False,{}) for case in bank("dev")]
    results=[]
    for rows,_ in pool.map(worker,tasks):
        log(out,"episodes.jsonl",rows[0])
        results.extend(rows)
    if phase=="MX00":
        prior=R/"E-0020/itinerary/runs/I02/rl-08.jsonl"
        ref={r["name"]:r for v in prior.read_text().splitlines() if (r:=json.loads(v))}
        exact=sum(all(ref[r["name"]][k]==r[k] for k in ("status","moves","steps")) for r in results)
        save(out/"identity.json",dict(exact=exact,n=len(results),reference=sha(prior)))
        if exact!=100:
            raise RuntimeError("MX00 and I02 differ")
    return summary(results)


def train(out,phase,net,pool):
    pilot=phase=="MX02P"
    torch.cuda.set_per_process_memory_fraction(min(1.,LIMIT/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    net=net.cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.035)
    if not pilot:
        opt.load_state_dict(torch.load(RUNS/"MX02P/adam.pt",map_location="cuda",weights_only=True))
    rng=np.random.default_rng(2602 if pilot else 2604)
    noise_rng=torch.Generator(device="cuda").manual_seed(2603 if pilot else 2605)
    group=defaultdict(list)
    for row in bank("train"):
        group[row["family"]].append(row["name"])
    others=sorted(set(group)-{"baffles","terraces","mazes","islands"})
    net.eval()
    sigma=.30
    if not pilot:
        with np.load(RUNS/"MX02P/panel.npz",allow_pickle=False) as data:
            x=torch.as_tensor(data["x"],device="cuda")
            commands=torch.as_tensor(data["commands"],device="cuda",dtype=torch.long)
    for step in (range(1,2) if pilot else range(2,13)):
        mean=parameters_to_vector(net.parameters())
        noise=torch.randn((4,mean.numel()),generator=noise_rng,device="cuda")
        torch.save(noise.cpu(),out/f"noise-{step:02}.pt")
        tasks=[]
        for pair in range(4):
            families=["baffles","terraces",str(rng.choice(["mazes","islands"])),*rng.choice(others,2,replace=False)]
            names=[str(rng.choice(group[f])) for f in families]
            for sign in (1,-1):
                perturbed=(mean.detach()+sign*sigma*noise[pair]).cpu().numpy()
                tasks.append((names,perturbed,"full",pilot and sign==1,dict(step=step,pair=pair,sign=sign)))
        rewards=[]
        captured=[]
        for rows,panel in pool.map(worker,tasks):
            rewards.append(np.mean([r["reward"] for r in rows]))
            for row in rows:
                log(out,"episodes.jsonl",row)
            captured.extend(panel)
        if pilot:
            if not captured:
                raise ValueError("No disagreements in the pilot")
            x=torch.as_tensor(np.stack([v[2] for v in captured]),device="cuda")
            commands=torch.tensor([v[3] for v in captured],device="cuda",dtype=torch.long)
            np.savez_compressed(out/"panel.npz",x=x.cpu().numpy(),commands=commands.cpu().numpy())
            save(out/"panel-locations.json",[[v[0],v[1]] for v in captured])
        with torch.no_grad():
            before=net.physical_probabilities(x,commands)
            before_move=net.physical_decisions(x,commands)
        rewards=np.asarray(rewards).reshape(4,2)
        deltas=torch.as_tensor(rewards[:,0]-rewards[:,1],device="cuda",dtype=mean.dtype)
        grad=(deltas[:,None]*noise).mean(0)/(2*sigma)
        opt.zero_grad(set_to_none=True)
        (-(mean*grad).sum()).backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            after=net.physical_probabilities(x,commands)
            diffs=(after-before).abs().amax(1)
            change=(parameters_to_vector(net.parameters())-mean).norm()
            metric=dict(step=step,returns=rewards.tolist(),grad=float(norm),delta=float(change),panel=len(x),
                        changed_prob=int((diffs>1.e-7).sum()),changed_argmax=int((before.argmax(1)!=after.argmax(1)).sum()),
                        changed_physical=int((before_move!=net.physical_decisions(x,commands)).sum()),
                        max_probability_delta=float(diffs.max()),allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved())
        log(out,"updates.jsonl",metric)
        torch.save({n:p.detach().cpu() for n,p in net.state_dict().items()},out/f"step-{step:02}.pt")
        print("RL",step,metric["grad"],metric["max_probability_delta"],flush=True)
        if metric["reserved"]>LIMIT:
            raise RuntimeError("PyTorch memory limit")
        if pilot and (not metric["changed_prob"] or not metric["delta"]):
            raise RuntimeError("No demonstrated CUDA change on pilot input panel")
    if pilot:
        torch.save(opt.state_dict(),out/"adam.pt")
    return dict(device=torch.cuda.get_device_name(),allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),episodes=40 if pilot else 440)


def run(phase,workers):
    out=RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    start=time.time()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(2601)
        net=Selector().eval()
        source=None
        if phase=="MX02T":
            source=RUNS/"MX02P/step-01.pt"
        if phase in ("MX03","MX04","MX05"):
            source=RUNS/"MX02T/step-12.pt"
        if source:
            net.load_state_dict(torch.load(source,map_location="cpu",weights_only=True))
        torch.save(net.state_dict(),out/"input.pt")
        sources=[Path(__file__),HERE/"policy_impl.py",HERE/"protocol.md",R/"E-0018/policy.py",
                 R/"E-0020/itinerary/policy_impl.py",R/"E-0020/completion/policy_impl.py",
                 R/"E-0021/barriers/policy_impl.py",R/"E-0021/barriers/structures.py",R/"E-0021/gating/policy_impl.py",
                 *(R/"E-0024"/n for n in ("policy_impl.py","route_base.py","corridors.cpp","corridors.dll")),
                 *(ROOT/"maze"/n for n in ("environment.py","grid.py","interface.py","memory.py","levels.py"))]
        split="train" if phase.startswith("MX02") else "dev"
        hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
        if hashes != json.loads((HERE/"source-lock.json").read_text(encoding="utf-8-sig")):
            raise ValueError("Registered code and protocol hashes differ")
        save(out/"manifest.json",dict(phase=phase,split=split,hash=BANKS[split][1],start=start,workers=workers,
             seed=2601,torch=str(torch.__version__),numpy=np.__version__,python=sys.version,weights={k:h for k,(_,h) in WEIGHTS.items()},
             source=str(source) if source else None,source_sha256=sha(source) if source else None,
             input_sha256=sha(out/"input.pt"),code=hashes))
        with ProcessPoolExecutor(workers,initializer=setup_worker,initargs=(split,)) as pool:
            handler=train if split=="train" else evaluate
            result=handler(out,phase,net,pool)
        result.update(seconds=time.time()-start,artifacts={p.name:sha(p) for p in out.iterdir()})
        save(out/"summary.json",result)
        print(phase,result.get("success",result.get("episodes")),flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=PHASES)
    parser.add_argument("--workers",type=int,choices=range(1,5),default=2)
    args=parser.parse_args()
    run(args.phase,args.workers)
