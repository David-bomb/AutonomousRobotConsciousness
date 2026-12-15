"""Registered E-0053 pilot, matched PPO arms, fixed dev comparisons."""
import argparse
from collections import Counter
import dataclasses
import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from data53 import (ARCHIVE, ARCHIVE_HASH, BlindView, DEV, E47, HERE, PINS, ROOT, Status, bank,
                    episode, lines, read, record, schedule, sha, worker, write)
from physical_policy import (
    Actor, CENTER, GUARD, GUARD_HASH, NUM, SIZE, TEACHER, TEACHER_HASH, make_actor, np,
    tie_masks, torch, vote_table,
)
from policy_impl import waypoint_vote

RUNS = HERE / "runs"
BUDGETS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
REF = ("moves", "status", "steps", "refuels", "repairs")
PILOTS = ("P02A", "P02B")
STEM = ("stem", "blocks", "context", "overview")


def sources():
    files = list(HERE.glob("*.py")) + [E47 / f for f in (
        "policy_impl.py", "direction_base.py", "guard_base.py", "route_base.py")]
    files += [ROOT / "results/E-0018/policy.py"] + list((ROOT / "maze").glob("*.py"))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def snapshot(net, path):
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, path)


def gate(out):
    initial = make_actor()
    assert sha(GUARD) == GUARD_HASH
    assert sha(ARCHIVE) == ARCHIVE_HASH
    data = {s: bank(s) for s in ("fit", "dev")}
    fields = [f.name for f in dataclasses.fields(BlindView)]
    assert fields == ["memory", "window", "position", "dx", "dy", "fuel_distance", "repair_distance", "last_move", "moved"]
    tab = vote_table().numpy()
    rng = np.random.default_rng(53000)
    worst = 0.
    witnesses = []
    for case in range(32):
        board = np.full((SIZE, SIZE), 3, np.uint8)
        if case >= 3:
            board[:] = rng.choice([1, 2, 3], (SIZE, SIZE), p=[.3, .25, .45])
        board.flat[CENTER] = 3
        if case == 2:
            board[8, 9] = 2
        from physical_policy import OFFSETS
        legal = np.array([2 not in (board[8+dy,8+dx],board[8,8+dx],board[8+dy,8]) for dx,dy in OFFSETS])
        masks = tie_masks(board, legal)
        assert not masks[CENTER]
        for prob in (rng.dirichlet(np.ones(NUM)), np.eye(1, NUM, CENTER).ravel()):
            expected, emass = waypoint_vote(board, legal, prob, details=True)
            parts = prob @ tab[masks]
            total = parts.sum()
            actual = parts / total if total else parts
            worst = max(worst, abs(total-emass), float(np.max(np.abs(actual-expected))))
        witnesses.append(dict(case=case, ties=int(np.sum((masks & (masks-1)) != 0)), legal=legal.tolist()))
    if worst > 1e-6 or not witnesses[0]["ties"]:
        raise ValueError(f"Projection mismatch {worst}")
    board = np.full((SIZE, SIZE), 3, np.uint8)
    legal = np.ones(8, bool)
    target = CENTER + SIZE + 2
    assert int(tie_masks(board, legal)[target]) == (1 << 1) | (1 << 5)
    board[8,9] = 2
    legal[[1,4,5]] = False
    assert int(tie_masks(board,legal)[target]) & ((1<<1)|(1<<5)) == 0
    board[:8] = 0
    legal[[0,7]] = False
    mask = tie_masks(board,legal)
    assert not mask[:8*SIZE].any()
    overview = torch.zeros(1,7,9,9)
    scalar = torch.zeros(1,18)
    base = [torch.from_numpy(board[None]),overview,scalar,torch.from_numpy(legal[None])]
    guard = torch.tensor([2])
    with torch.no_grad():
        direct = initial.spatial(*base)[0].softmax(-1)
        for masks in (torch.from_numpy(mask[None]),torch.zeros(1,NUM,dtype=torch.uint8)):
            prob,_,share = initial(*base,masks,guard)
            assert torch.allclose(prob.sum(1),torch.ones(1)) and not prob[:,~legal].any()
            if not masks.any():
                expect = share[:,None]*torch.nn.functional.one_hot(guard,8)+(1-share[:,None])*direct
                assert torch.equal(prob,expect)
    snapshot(initial, out / "initial.pt")
    write(out/"result.json", dict(worst=worst, cases=witnesses, fields=fields,
          counts={s:len(rows) for s,rows in data.items()}, teacher=sha(TEACHER), guard=sha(GUARD),
          archive_sha256=sha(ARCHIVE),manual_E_SE=True,padding=True,fallback=True,
          initial_sha256=sha(out/"initial.pt"), starting_gate=float(initial.gate.bias.detach().sigmoid().item())))


def evaluate(pool, path, out, tag):
    if sha(ARCHIVE)!=ARCHIVE_HASH:
        raise ValueError("G05 reference changed")
    dev = bank("dev")
    archived = {r["name"]:r for r in lines(ARCHIVE)}
    complete = []
    for result, _ in pool.imap_unordered(episode, [(row, path, i, None) for i,row in enumerate(dev)]):
        record(out/f"{tag}.jsonl", result)
        complete.append(result)
    ordered = sorted(complete, key=lambda x:x["serial"])
    gained = [r["name"] for r in ordered if r["success"] and not archived[r["name"]]["success"]]
    lost = [r["name"] for r in ordered if not r["success"] and archived[r["name"]]["success"]]
    changed = [r["name"] for r in ordered if any(r[k] != archived[r["name"]][k] for k in REF)]
    score = dict(tag=tag, weight=sha(path), score=sum(r["success"] for r in ordered),
                 success_steps=sum(r["steps"] for r in ordered if r["success"]),
                 changed=changed, gains=gained, losses=lost,
                 family_success=Counter(r["family"] for r in ordered if r["success"]),
                 stops=Counter(r["status"] for r in ordered),
                 longest_failures=[(r["name"],r["steps"],r["status"]) for r in
                    sorted((r for r in ordered if not r["success"]),key=lambda r:-r["steps"])[:10]],
                 mean_gate=sum(r["mean_gate"]*r["steps"] for r in ordered)/sum(r["steps"] for r in ordered),
                 guard_disagreement=sum(r["deviated"].count("1") for r in ordered)/sum(r["steps"] for r in ordered))
    write(out/f"{tag}-score.json",score)
    if tag == "initial" and (score["score"] != 63 or changed):
        raise ValueError("Initial greedy policy differs from G05")
    return score


def group_of(name):
    if name.startswith("gate."):
        return "gate"
    group = name.split(".")[1]
    return group if group in ("direct", "point") else "trunk"


def update(net, opt, collected, rng, proof_path):
    records, packs = zip(*collected)
    rewards = np.array([row["reward"] for row in records], np.float64)
    adv = (rewards - rewards.mean()) * (len(rewards)/(len(rewards)-1))
    inputs = [np.concatenate(xs) for xs in zip(*(p[0] for p in packs))]
    actions = np.fromiter((int(a) for row in records for a in row["moves"]),dtype=np.int64)
    advantages = np.repeat(adv, [r["steps"] for r in records]).astype(np.float32)
    old = np.concatenate([p[1] for p in packs])
    n = len(actions)
    before = {k:v.detach().clone() for k,v in net.named_parameters()}
    audit = {}
    grad_peak = {k:0. for k in ("trunk","direct","point","gate")}
    derivatives = {"point_probability":0., "physical_probability":0.}
    panel = [torch.as_tensor(x[:64],device="cuda") for x in inputs]
    with torch.no_grad():
        prob_before = net(*panel)[0]
    ratios = []
    for epoch in range(2):
        order = rng.permutation(n)
        for start in range(0,n,64):
            ix = order[start:start+64]
            xx = [torch.as_tensor(x[ix],device="cuda") for x in inputs]
            a, prev, advantage = [torch.as_tensor(x[ix],device="cuda") for x in (actions,old,advantages)]
            prob, point, share = net(*xx)
            take = prob.gather(1,a[:,None]).squeeze(1).clamp_min(1e-38)
            ratio = (take.log()-prev).exp()
            loss = -torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage).mean()
            probing = start == 0 and epoch == 0
            if probing:
                point.retain_grad()
                prob.retain_grad()
                audit["initial_ratio_error"] = float((ratio.detach()-1).abs().max())
                if not torch.isfinite(ratio).all() or audit["initial_ratio_error"]>1e-4:
                    raise ValueError(f"Initial CPU/CUDA probability ratio mismatch {audit['initial_ratio_error']}")
                audit["indices"] = ix.tolist()
                audit["prob_taken"] = take.detach().cpu().tolist()
                audit["old_logp"] = prev.detach().cpu().tolist()
                audit["actions"] = a.cpu().tolist()
                audit["advantages"] = advantage.cpu().tolist()
            opt.zero_grad()
            loss.backward()
            if probing:
                derivatives["point_probability"] = float(point.grad.norm())
                derivatives["physical_probability"] = float(prob.grad.norm())
                for k,v in net.named_parameters():
                    if v.grad is not None:
                        g = group_of(k)
                        grad_peak[g] = max(grad_peak[g], float(v.grad.norm()))
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            ratios.append(float(((ratio.detach()-1).abs()>.2).float().mean()))
    with torch.no_grad():
        deltas = {k:0. for k in grad_peak}
        for k,v in net.named_parameters():
            g = group_of(k)
            deltas[g] = max(deltas[g],float((v-before[k]).abs().max()))
        after = net(*panel)[0]
        changed = float((after-prob_before).abs().max())
        if proof_path:
            np.savez_compressed(proof_path,**{f"x{i}":x[:64] for i,x in enumerate(inputs)},
                                before=prob_before.cpu().numpy(),after=after.cpu().numpy())
    return dict(transitions=n,mean_reward=float(rewards.mean()),advantages=adv.tolist(),
                grad_by_group=grad_peak,delta_by_group=deltas,derivatives=derivatives,
                physical_delta=changed,probe=audit,clip_fraction=float(np.mean(ratios)),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())


def train(pool, out, phase):
    arm = phase[-1]
    pilot = phase.startswith("P02")
    n = 16 if pilot else read(HERE/"budget.json")["N"]
    shift = 1000 if pilot else 0
    torch.manual_seed(53003+shift)
    rng = np.random.default_rng(53003+shift)
    rows = schedule(bank("fit"),53001+shift,n)
    write(out/"schedule.json",[r["name"] for r in rows])
    source = RUNS/"P00/initial.pt"
    net = make_actor(arm,source).cuda()
    opt = torch.optim.Adam([dict(params=[p for p in net.spatial.parameters() if p.requires_grad],lr=1e-4),
                            dict(params=net.gate.parameters(),lr=.003)])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for lo in range(0,n,16):
        jobs = [(rows[i],source,i,53002+shift) for i in range(lo,lo+16)]
        collected = []
        for result,bundle in pool.imap_unordered(episode,jobs):
            record(out/"episodes.jsonl",result)
            collected.append((result,bundle))
        collected.sort(key=lambda pair:pair[0]["serial"])
        stats = update(net,opt,collected,rng,out/"probe.npz" if pilot else None)
        done = lo+16
        source = out/f"u-{done:05d}.pt"
        snapshot(net,source)
        stats.update(completed=done,score=sum(pair[0]["success"] for pair in collected),
                     sha256=sha(source),elapsed_seconds=time.monotonic()-start)
        record(out/"updates.jsonl",stats)
        print(phase,done,n,stats["score"],round(stats["elapsed_seconds"],2),flush=True)
        checks = ["point","direct","gate"] + (["trunk"] if arm=="A" else [])
        if pilot and (not all(stats["grad_by_group"][k]>0 and stats["delta_by_group"][k]>0 for k in checks)
                      or min(stats["derivatives"].values()) <= 0 or stats["physical_delta"]<=0
                      or (arm=="B" and stats["delta_by_group"]["trunk"] != 0)):
            raise ValueError("Physical gradient/update check failed")
    write(out/"result.json",dict(N=n,seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
                                 final=str(source),weights=sha(source),pilot=pilot))


def budget(out):
    a,b = [sorted(lines(RUNS/p/"episodes.jsonl"),key=lambda r:r["serial"]) for p in PILOTS]
    if a!=b or len(a)!=16:
        raise ValueError("Pilots had different pre-update traces or gates")
    secs = [read(RUNS/p/"result.json")["seconds"] for p in PILOTS]
    n = max([32]+[x for x in BUDGETS if x*sum(secs)/16<=3600])
    outcome = dict(N=n,seconds=secs,prediction_seconds=n*sum(secs)/16,paired_pilot_traces=len(a))
    write(HERE/"budget.json",outcome)
    write(out/"result.json",outcome)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["P00","P01",*PILOTS,"budget","P03A","P03B","P04"])
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    args = parser.parse_args()
    phase = args.phase
    out = RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    try:
        worker()
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        if phase != "P00":
            lock = read(RUNS/"P00/manifest.json")["sources"]
            if lock != sources():
                raise RuntimeError("Registered sources changed")
        write(out/"manifest.json",dict(sources=sources(),phase=phase,pins={str(p.relative_to(ROOT)):h for p,h in PINS.items()},
              started=datetime.datetime.now().astimezone().isoformat(),torch=str(torch.__version__),numpy=np.__version__,
              python=sys.version,command=sys.argv,workers=args.workers,teacher=TEACHER_HASH,guard=GUARD_HASH))
        if phase=="P00":
            gate(out)
            return
        if phase=="budget":
            budget(out)
            return
        if phase.startswith(("P02","P03")):
            assert read(RUNS/"P01/initial-score.json")["changed"] == []
            limit = min(1., (1800*1024**2) / torch.cuda.get_device_properties(0).total_memory)
            torch.cuda.set_per_process_memory_fraction(limit)
        with mp.get_context("spawn").Pool(args.workers,initializer=worker) as pool:
            if phase=="P01":
                evaluate(pool,RUNS/"P00/initial.pt",out,"initial")
            elif phase=="P04":
                n=read(HERE/"budget.json")["N"]
                candidates=[]
                for arm in "AB":
                    for count in (n//2,n):
                        path = RUNS/f"P03{arm}"/f"u-{count:05d}.pt"
                        sc = evaluate(pool,path,out,f"{arm}-{count}")
                        candidates.append(((-sc["score"],sc["success_steps"],count,arm),path,sc))
                _,path,sc=min(candidates)
                (out/"selected.pt").write_bytes(path.read_bytes())
                write(out/"selection.json",dict(chosen=sc,weight=sha(path),source=str(path)))
            else:
                train(pool,out,phase)
    except BaseException:
        (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    main()
