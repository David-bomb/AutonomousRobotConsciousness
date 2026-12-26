"""Registered native M-series. Each process can open only the two named banks."""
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
sys.path[:0] = [str(ROOT), str(ROOT / "results/E-0018")]
from maze.environment import Environment, Status
from maze.levels import Level
from policy import MOVES, BlindView
from policy_impl import Encoder, Network
import numpy as np
import torch

BANKS = {
    "train": (ROOT/"results/E-0020/train-extra/train.jsonl", "def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"),
    "dev": (ROOT/"results/E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")
}
BASE = ROOT/"results/E-0020/itinerary/runs/I02/frozen.pt"
RUNS = HERE/"runs"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def append(p, value):
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")


def bank(key):
    p, expected = BANKS[key]
    if sha(p) != expected:
        raise ValueError("unapproved map bank")
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]


def initial():
    torch.manual_seed(25021)
    if sha(BASE) != "2af54dc966afba669530c439c99c49d401a46135a79ec8ceb58b01f6f01df695":
        raise ValueError("base mismatch")
    net = Network()
    net.base.load_state_dict(torch.load(BASE, weights_only=True, map_location="cpu"))
    return net


def trip(row, net, mode, rng=None, panel=None):
    text = "\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])
    env = Environment(Level.parse(text))
    enc = Encoder(net, mode)
    other = Encoder(net, "raw") if panel is not None else None
    device = next(net.parameters()).device
    moves, labels = [], []
    active = 0
    exact = err = 0.
    while env.status is Status.RUNNING:
        current = BlindView.observe(env.view)
        m, v, b = enc.encode(current)
        if other is not None and m[0] > 0 and active % 5 == 0:
            baseline, raw_votes, _ = other.encode(current)
            append(panel, dict(name=row["name"], step=env.steps, family=row["family"],
                fit_error=float((1/m[2]-1)/.18), raw_error=float((1/baseline[2]-1)/.18),
                fit_exact=float(m[4]), raw_exact=float(baseline[4]),
                votes_differ=bool(np.max(np.abs(v-raw_votes)) > 1e-6)))
        with torch.no_grad():
            logits = net(*(torch.as_tensor(a, device=device) for a in (m, v, b)))
            if m[0] > 0:
                active += 1
                exact += m[4]
                err += (1/m[2]-1)/.18
            if rng is not None and m[0] > 0:
                p = (logits / .65).softmax(-1).cpu().numpy().astype(float)
                action = int(rng.choice(8, p=p/p.sum()))
                labels.append((m, v, b, action))
            else:
                action = int(logits.argmax())
        moves.append(str(action))
        env.step(MOVES[action])
    result = dict(name=row["name"], family=row["family"], status=env.status.name,
                  steps=env.steps, active=active, success=int(env.status is Status.SUCCESS),
                  min_error_sum=float(err), exact_fraction_sum=float(exact), moves="".join(moves))
    return result, labels


def evaluate(net, mode, tag, out):
    rows = []
    for row in bank("dev"):
        result, _ = trip(row, net, mode, panel=out/"paired-readings.jsonl" if out.name=="M01b" else None)
        append(out / f"{tag}.jsonl", result)
        rows.append(result)
    fam = Counter(r["family"] for r in rows if r["success"])
    summary = dict(tag=tag, success=sum(fam.values()), families=dict(fam),
                   statuses=dict(Counter(r["status"] for r in rows)), active=sum(r["active"] for r in rows))
    append(out/"scores.jsonl", summary)
    print(summary, flush=True)
    return summary["success"], fam["mazes"]+fam["trees"]


def train(net, opt, rng, start, end, out):
    data = bank("train")
    groups = [[row for row in data if row["family"] == f] for f in ("trees","mazes")]
    groups.append([row for row in data if row["family"] not in ("trees","mazes")])
    for u in range(start, end+1):
        batch = [group[i] for group in groups for i in rng.choice(len(group), size=4, replace=False)]
        before = {k:p.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
        opt.zero_grad()
        probe = []
        for row in batch:
            result, labels = trip(row, net, "fit", rng)
            reward = result["success"] - .001*min(150,result["steps"])
            append(out/"train.jsonl", dict(**result,reward=reward,update=u))
            if not labels:
                continue
            m,v,b,a = zip(*labels)
            inputs = [torch.as_tensor(np.stack(xs),device="cuda") for xs in (m,v,b)]
            logits = net(*inputs)
            actions = torch.tensor(a,device="cuda")[:,None]
            loss = -(reward-.5)*(logits/.65).log_softmax(-1).gather(1,actions).sum()/12
            loss.backward()
            probe.append(([xs[:12] for xs in inputs],logits[:12].detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
        opt.step()
        with torch.no_grad():
            delta = max(float((p-before[k]).abs().max()) for k,p in net.named_parameters() if k in before)
            dl = max((float((net(*inp)-v).abs().max()) for inp,v in probe),default=0.)
            flips = sum(int((net(*inp).argmax(-1)!=v.argmax(-1)).sum()) for inp,v in probe)
            dp = max((float(((net(*inp)/.65).softmax(-1)-(v/.65).softmax(-1)).abs().max())
                      for inp,v in probe), default=0.)
        append(out/"updates.jsonl",dict(update=u,weights=delta,logits=dl,probabilities=dp,flips=flips,norm=norm,
            device="cuda",gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
        if u==1 and (delta<=0 or dl<=0 or dp<=0):
            raise RuntimeError("no demonstrated RL update")
        if u in (4,8):
            torch.save(net.state_dict(),out/f"rl-{u:02}.pt")
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("M00","M01a","M01b","M02P","M02T","M03"))
    run=parser.parse_args().run
    out=RUNS/run
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    write(out/"inputs.json",dict(run=run,start=time.time(),banks={k:v[1] for k,v in BANKS.items()},
        sha256={p.name:sha(p) for p in (Path(__file__),HERE/"policy_impl.py",HERE/"route_base.py",
        HERE/"lattice.cpp",HERE/"lattice.dll",BASE)}))
    net=initial()
    if run in ("M00","M01a","M01b"):
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(net.eval(),{"M00":"off","M01a":"raw","M01b":"fit"}[run],"initial",out)
    elif run in ("M02P","M02T"):
        net.cuda()
        opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.006)
        rng=np.random.default_rng(25021)
        if run=="M02P":
            train(net,opt,rng,1,1,out)
        else:
            chk=torch.load(RUNS/"M02P/resume.pt",map_location="cuda",weights_only=True)
            net.load_state_dict(chk["net"])
            opt.load_state_dict(chk["opt"])
            rng.bit_generator.state=chk["rng"]
            train(net,opt,rng,2,8,out)
    else:
        best=None
        for u in (4,8):
            p=RUNS/"M02T"/f"rl-{u:02}.pt"
            net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
            score=evaluate(net.eval(),"fit",f"rl-{u:02}",out)
            if best is None or score>best:
                best=score
                (out/"frozen.pt").write_bytes(p.read_bytes())


if __name__=="__main__":
    main()
