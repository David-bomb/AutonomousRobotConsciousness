import argparse
from collections import Counter
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from policy_impl import (Actor, BlindView, Correction, G, HERE, MOVES, ROOT, certificate,
                         foundation, guarded, load_policy, np, regions, sha, torch)
from maze.environment import Environment, Status
from maze.levels import Level

RUNS = HERE / "runs"
BANKS = {
    "train": (HERE.parent/"E-0020/train-t01/train.jsonl", "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"),
    "dev": (HERE.parent/"E-0018/data/dev.jsonl", "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537")}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(v) for v in path.read_text(encoding="utf-8-sig").splitlines()]


def log(path, value):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, separators=(",",":"))+"\n")


def bank(split):
    path, checksum = BANKS[split]
    if sha(path)!=checksum:
        raise ValueError(f"{split} hash differs")
    data = lines(path)
    if len({r["name"] for r in data})!=(8000 if split=="train" else 100):
        raise ValueError("Unexpected bank size")
    return data


def panel(data):
    rng = np.random.default_rng(4801)
    samples = []
    for family in sorted({r["family"] for r in data}):
        ids = [i for i,r in enumerate(data) if r["family"]==family]
        samples.extend(rng.permutation(ids)[:24].tolist())
    assert len(samples)==240
    pool = sorted(set(range(len(data)))-set(samples))
    return samples, np.random.default_rng(4803).permutation(pool)[:256].tolist()


def setup():
    torch.set_num_threads(1)


def env_for(row):
    return Environment(Level.parse("\n".join([row["name"], f'{row["fuel"]} {row["health"]}', *row["grid"]])))


def fixture(out):
    def view(mem, x, y, goal, last=None, moved=None):
        w, h = len(mem[0]), len(mem)
        win = tuple("".join(mem[j][i] if 0<=i<w and 0<=j<h else "#" for i in range(x-1,x+2))
                    for j in range(y-1,y+2))
        return BlindView(mem,win,(x,y),goal[0]-x,goal[1]-y,None,None,last,moved)

    checks = {}
    def check(label, actual, expected):
        checks[label] = {"actual":actual, "expected":expected}
        save(out/"checks.json",checks)
        assert actual==expected, label

    right = next(m for m in MOVES if m.value==(1,0))
    line = ("...F...B",)
    check("coverage gap across F", certificate(view(line,6,0,(7,0)))[0], (False,False,True,False,False))
    check("terminal B is a center", certificate(view(line,7,0,(7,0)))[0][2], True)
    check("remote premark and hidden B", certificate(view(("..??F?",),0,0,(5,0)))[0][2:4], (False,True))
    check("previous F", certificate(view(line,4,0,(7,0),right,True))[0][4], True)
    check("blocked command leaves previous=current", certificate(view(line,4,0,(7,0),right,False))[0][4], False)
    check("current F", certificate(view(line,3,0,(7,0)))[0][4], True)
    # Two opposite roads in a square. Both off-diagonal cells are F. Removing F
    # as a center retains the real diagonal edge. Blocking one support removes it.
    for glyph,expected in [("F", True), ("#", False)]:
        mem = (".F#", glyph+".#", "##B")
        _,_,groups,_ = regions(mem,8,False)
        labels = groups[0][2]
        check("both supports traversable "+glyph, bool(labels[0]==labels[4]), expected)
    torch.manual_seed(4804)
    torch.save(Correction().state_dict(),out/"initial.pt")
    save(out/"summary.json",dict(passed=len(checks),weights=sha(out/"initial.pt")))


def audit_episode(row):
    env = env_for(row)
    legacy = lru_cache(maxsize=64)(guarded.GuardedPolicy(foundation()))
    path = RUNS/"FL00/initial.pt"
    local, graph = (load_policy(path,m) for m in ("local","global"))
    counts = [Counter(),Counter()]
    seen = set()
    moves, bits, history, diffs, examples = [], [], [], [], []
    while True:
        v = BlindView.observe(env.view)
        certs = certificate(v)
        truth = (env.refuels>0,env.repairs>0)
        fresh = v not in seen
        seen.add(v)
        kinds = []
        extra_here = False
        for k,c in enumerate(certs):
            e20,loc,g,neg,direct = c
            flags = (truth[k],e20,loc,g,neg,direct)
            kinds.append(sum(int(b)<<i for i,b in enumerate(flags)))
            extra = g and not loc
            extra_here |= extra
            values = dict(views=1,truth=truth[k],e20=e20,local=loc,graph=g,negative=neg,
                extra=extra,extra_unique=extra and fresh,false_pos=g and not truth[k],
                false_neg=neg and truth[k],unknown=not(g or neg),direct=direct)
            counts[k].update(values)
            if (extra or values["false_pos"] or values["false_neg"]) and len(examples)<2:
                examples.append(dict(step=env.steps,kind="FR"[k],position=v.position,memory=v.memory,
                    last=v.last_move.name if v.last_move else None,moved=v.moved,flags=kinds[-1]))
        bits.append(kinds)
        history.append([env.refuels,env.repairs])
        if env.status is not Status.RUNNING:
            break
        if extra_here:
            a,b = local(v),graph(v)
            if a!=b:
                diffs.append([env.steps,MOVES.index(a),MOVES.index(b)])
        action = legacy(v)
        moves.append(str(MOVES.index(action)))
        env.step(action)
    return dict(name=row["name"],family=row["family"],status=env.status.name,moves="".join(moves),
                counts=counts,flags=bits,visits=history,unique=len(seen),different_actions=diffs,examples=examples)


def native(job):
    row,path,mode,seed = job
    env = env_for(row)
    actor = load_policy(path,mode)
    rng = np.random.default_rng(seed)
    recorded = {}
    moves = []
    choose = lru_cache(maxsize=128)(actor)
    while env.status is Status.RUNNING:
        view = BlindView.observe(env.view)
        if seed is None:
            action = choose(view)
        else:
            if view not in recorded:
                x, base = actor.encode(view)
                with torch.no_grad():
                    logits = actor.net(torch.from_numpy(x),torch.from_numpy(base))
                    probs = (logits.double()/.75).softmax(-1).numpy()
                recorded[view] = (x,base,probs,np.zeros(8,np.int32))
            _,_,probs,counts = recorded[view]
            i = int(rng.choice(8,p=probs))
            counts[i] += 1
            action = MOVES[i]
        moves.append(str(MOVES.index(action)))
        env.step(action)
    success = env.status is Status.SUCCESS
    result = dict(name=row["name"],family=row["family"],status=env.status.name,success=success,steps=env.steps,
                  moves="".join(moves),seed=seed,reward=float(success)-.0005*min(env.steps,150))
    data = tuple(np.stack(vals) for vals in zip(*recorded.values())) if recorded else ()
    return result,data


def evaluate(phase,out,pool):
    dev = bank("dev")
    source = RUNS/("FL00/initial.pt" if phase.startswith("FL02") else "FL03t/u16.pt")
    mode = "local" if phase.endswith("L") else "global"
    rows = []
    for r,_ in pool.imap(native,[(row,source,mode,None) for row in dev]):
        log(out/"episodes.jsonl",r)
        rows.append(r)
    save(out/"summary.json",dict(n=len(rows),success=sum(r["success"] for r in rows),
         weights=sha(source),mode=mode,episodes_sha256=sha(out/"episodes.jsonl")))


def train(phase,out,pool):
    rows = bank("train")
    _,ids = panel(rows)
    pilot = phase=="FL03p"
    source = RUNS/("FL00/initial.pt" if pilot else "FL03p/u01.pt")
    net = load_policy(source).net.cuda()
    opt = torch.optim.Adam(net.parameters(),lr=.002)
    if not pilot:
        opt.load_state_dict(torch.load(RUNS/"FL03p/adam.pt",weights_only=True,map_location="cuda"))
    for u in ([1] if pilot else range(2,17)):
        episodes = []
        jobs = [(rows[i],source,"global",48040000+j) for j,i in enumerate(ids[(u-1)*16:u*16],(u-1)*16)]
        for ep in pool.imap(native,jobs):
            log(out/"episodes.jsonl",dict(update=u,**ep[0]))
            episodes.append(ep)
        mean = np.mean([r["reward"] for r,_ in episodes])
        before = net.layers[-1].weight.detach().clone()
        opt.zero_grad()
        maxerr = 0.
        probe = []
        for r,(x,base,old,counts) in episodes:
            for start in range(0,len(x),128):
                sl = slice(start,start+128)
                xx,bb,cc = [torch.as_tensor(z[sl],device="cuda") for z in (x,base,counts)]
                lp = (net(xx,bb)/.75).log_softmax(-1)
                maxerr = max(maxerr,float(np.abs(lp.detach().exp().cpu().numpy()-old[sl]).max()))
                if len(probe)<32:
                    probe.append((xx[:8],bb[:8],lp[:8].detach().exp()))
                objective = (lp*cc).sum()*(r["reward"]-mean)/(16*r["steps"])
                (-objective).backward()
        grad = float(net.layers[-1].weight.grad.norm())
        opt.step()
        source = out/f"u{u:02}.pt"
        torch.save(net.state_dict(),source)
        with torch.no_grad():
            deltas = [((net(xx,bb)/.75).softmax(-1)-old).abs().amax(-1) for xx,bb,old in probe]
            dif = torch.cat(deltas)
        peak = torch.cuda.max_memory_reserved()
        stat = dict(update=u,n=len(episodes),success=sum(r["success"] for r,_ in episodes),mean_reward=mean,
             max_cpu_cuda_prob_error=maxerr,grad=grad,weight_delta=float((net.layers[-1].weight-before).detach().norm()),
             changed=int((dif>1e-8).sum()),probed=len(dif),max_prob_delta=float(dif.max()),peak_reserved=peak,weights=sha(source))
        log(out/"metrics.jsonl",stat)
        print(phase,stat,flush=True)
        if peak>.6*1024**3 or maxerr>2e-5 or (pilot and (not grad or not stat["changed"])):
            raise RuntimeError("Pilot/update diagnostic failed")
    torch.save(opt.state_dict(),out/"adam.pt")
    save(out/"summary.json",dict(last=stat,source=sha(source),episodes=sha(out/"episodes.jsonl")))


def main(phase):
    out = RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    try:
        save(out/"inputs.json",dict(phase=phase,started=time.time(),code={p.name:sha(p) for p in (HERE/"experiment.py", HERE/"policy_impl.py")},banks=BANKS["train"][1] if phase in ("FL01","FL03p","FL03t") else BANKS["dev"][1] if phase!="FL00" else None))
        if phase=="FL00":
            fixture(out)
            return
        with multiprocessing.get_context("spawn").Pool(2,initializer=setup) as pool:
            if phase=="FL01":
                rows = bank("train")
                samples,_ = panel(rows)
                totals = [Counter(),Counter()]
                maps = changes = 0
                for r in pool.imap(audit_episode,[rows[i] for i in samples]):
                    log(out/"episodes.jsonl",r)
                    for d,c in zip(totals,r["counts"]):
                        d.update(c)
                    maps += any(d["extra"] for d in r["counts"])
                    changes += bool(r["different_actions"])
                save(out/"summary.json",dict(counts=totals,extra_maps=maps,changed_maps=changes,n=len(samples),episodes=sha(out/"episodes.jsonl")))
                if any(c["false_pos"] or c["false_neg"] for c in totals):
                    raise ValueError("Unsound certificate")
            elif phase.startswith("FL03"):
                train(phase,out,pool)
            else:
                evaluate(phase,out,pool)
        print(phase,load(out/"summary.json"),flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("FL00","FL01","FL02L","FL02G","FL03p","FL03t","FL04G","FL04L"))
    main(p.parse_args().phase)
