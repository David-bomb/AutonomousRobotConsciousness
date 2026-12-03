"""Paired native episodes for the first-exit hypothesis."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"results/E-0018")]
from maze.environment import Environment, Status
from maze.grid import wave
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network
import numpy as np
import torch


RUNS = HERE/"runs"
BANKS = {
    "train": (ROOT/"results/E-0020/train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    "dev": (ROOT/"results/E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"),
}
BASE = ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
BASE_SHA = "a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank(key):
    path, digest = BANKS[key]
    if sha(path) != digest:
        raise ValueError(f"{key} hash mismatch")
    return [json.loads(v) for v in path.read_text(encoding="utf-8").splitlines()]


def write(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def append(path, data):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(data,ensure_ascii=False)+"\n")


def episode(row, net, mode, rng=None, learn_reward=False):
    level = Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    env = Environment(level)
    encoder = Encoder(net,mode)
    device = next(net.select.parameters()).device
    seq, items = [], []
    reasons = Counter()
    changed = 0
    while env.status is Status.RUNNING:
        ctx, prior, alternatives, reason = encoder.encode(BlindView.observe(env.view))
        reasons[reason]+=1
        action = int(alternatives[0])
        if alternatives[1] != alternatives[0] and prior[1] > -999:
            args = [torch.as_tensor(v,device=device) for v in (ctx,prior,alternatives)]
            with torch.no_grad():
                logits = net(*args)
            if rng is None:
                action = int(logits.argmax())
            else:
                probs = (logits/.7).softmax(-1).cpu().numpy().astype(float)
                action = int(rng.choice(8,p=probs/probs.sum()))
                items.append((ctx,prior,alternatives,action))
        changed += action != alternatives[0]
        seq.append(str(action))
        env.step(MOVES[action])
    result = dict(name=row["name"],family=row["family"],success=int(env.status is Status.SUCCESS),
                  status=env.status.name,steps=env.steps,moves="".join(seq),changed=int(changed),geometry=reasons)
    if learn_reward:
        distances = {p:d for p,d,_ in wave(level.grid,[level.goal])}
        start = distances[level.start]
        progress = (start-distances[env.position])/max(1,start)
        result["reward"] = result["success"] + .10*np.clip(progress,-1.,1.) - .001*min(env.steps,150)
    return result, items


def evaluate(net, mode, out, tag):
    data = []
    for row in bank("dev"):
        result, _ = episode(row,net,mode)
        append(out/f"{tag}.jsonl",result)
        data.append(result)
    good = [r for r in data if r["success"]]
    families = Counter(r["family"] for r in good)
    source = ROOT/"results/E-0021/conditional/runs/G05-u12-dev.jsonl"
    expected = {r["name"]:r for r in (json.loads(s) for s in source.read_text(encoding="utf-8").splitlines())}
    gained = [r["name"] for r in good if expected[r["name"]]["status"]!="SUCCESS"]
    lost = [r["name"] for r in data if not r["success"] and expected[r["name"]]["status"]=="SUCCESS"]
    diff = [r["name"] for r in data if any(r[k]!=expected[r["name"]][k] for k in ("status","moves"))]
    score = dict(tag=tag,score=len(good),families=families,stops=Counter(r["status"] for r in data),
                 acquired=gained,lost=lost,changed_traces=len(diff),changed_commands=sum(r["changed"] for r in data))
    append(out/"scores.jsonl",score)
    if mode=="off" and diff:
        raise RuntimeError("G05 baseline changed")
    return len(good), families["trees"]+families["mazes"]


def train(net,opt,rng,start,end,out,pilot):
    data = bank("train")
    groups = {k:[r for r in data if r["family"]==k] for k in sorted({r["family"] for r in data})}
    for u in range(start,end+1):
        baseline = [p.detach().clone() for p in net.select.parameters()]
        opt.zero_grad()
        panel, advantages = [], []
        batch = [g[int(rng.integers(len(g)))] for g in groups.values()]
        for row in batch:
            control,_ = episode(row,net,"off",learn_reward=True)
            sampled,items = episode(row,net,"current",rng=rng,learn_reward=True)
            adv = sampled["reward"]-control["reward"]
            advantages.append(float(adv))
            append(out/"train.jsonl",dict(update=u,control=control,sampled=sampled,advantage=adv))
            if not items:
                continue
            ctx,prior,alternatives,actions = zip(*items)
            args = [torch.as_tensor(np.stack(v),device="cuda") for v in (ctx,prior,alternatives)]
            logits = net(*args)
            picks = torch.tensor(actions,device="cuda")[:,None]
            loss = -adv*(logits/.7).log_softmax(-1).gather(1,picks).sum()/len(batch)
            loss.backward()
            panel.append(([v[:12] for v in args],logits[:12].detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(net.select.parameters(),1.))
        opt.step()
        with torch.no_grad():
            dw = max(float((p-b).abs().max()) for p,b in zip(net.select.parameters(),baseline))
            outputs = [net(*args) for args,_ in panel]
            dp = max((float(((z/.7).softmax(-1)-(old/.7).softmax(-1)).abs().max())
                      for z,(_,old) in zip(outputs,panel)),default=0.)
            flips = sum(int((z.argmax(-1)!=old.argmax(-1)).sum()) for z,(_,old) in zip(outputs,panel))
        append(out/"updates.jsonl",dict(update=u,device="cuda",gpu=torch.cuda.get_device_name(),weights=dw,
               physical_probabilities=dp,flips=flips,advantages=advantages,norm=norm,peak=torch.cuda.max_memory_reserved()))
        if u in (10,25,40):
            torch.save(net.state_dict(),out/f"rl-{u:02}.pt")
        if pilot and dp>0 and dw>0:
            break
        if pilot and u==end:
            raise RuntimeError("no demonstrated physical update in five batches")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,update=u),out/"resume.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag",choices=("W00","W01u","W01i","W02P","W02T","W03"))
    tag = parser.parse_args().tag
    out = RUNS/tag
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(38002)
    if sha(BASE)!=BASE_SHA:
        raise ValueError("unapproved G05")
    net = Network().eval()
    net.guard.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    write(out/"inputs.json",dict(tag=tag,time=time.time(),seed=38002,banks={k:v[1] for k,v in BANKS.items()},
          base=BASE_SHA,code={p.name:sha(p) for p in HERE.glob("*.py")}))
    if tag in ("W00","W01u","W01i"):
        mode = {"W00":"off","W01u":"uniform","W01i":"current"}[tag]
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(net,mode,out,"initial")
    elif tag in ("W02P","W02T"):
        net.select.cuda()
        opt = torch.optim.Adam(net.select.parameters(),lr=.004)
        rng = np.random.default_rng(38002)
        start = 1
        if tag=="W02T":
            chk = torch.load(RUNS/"W02P/resume.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(chk["net"])
            opt.load_state_dict(chk["opt"])
            rng.bit_generator.state = chk["rng"]
            start = chk["update"]+1
        train(net,opt,rng,start,5 if tag=="W02P" else 40,out,tag=="W02P")
    else:
        best = None
        for u in (10,25,40):
            path = RUNS/"W02T"/f"rl-{u:02}.pt"
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            score = evaluate(net,"current",out,f"rl-{u:02}")
            if best is None or score>best:
                best=score
                (out/"frozen.pt").write_bytes(path.read_bytes())


if __name__=="__main__":
    main()
