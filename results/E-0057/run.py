"""Registered E57 phases. Each invocation has a fixed source bank and exclusive output."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from policy_impl import BlindView, HERE, MOVES, Model, Policy, ROOT
from maze.environment import Environment, Status
from maze.levels import Level

RUN = HERE/"runs"
DEV = ROOT/"results/E-0018/data/dev.jsonl"
TRAIN = ROOT/"results/E-0020/train-t01/train.jsonl"
BASE = ROOT/"results/E-0021/conditional/runs/dagger-frozen.pt"
REF = BASE.with_name("G05-u12-dev.jsonl")
PINS = {DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        BASE:"a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
        REF:"ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    if path in PINS and sha(path) != PINS[path]:
        raise ValueError(f"input SHA mismatch: {path.name}")
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def dump(path, item):
    with path.open("x",encoding="utf-8") as f:
        json.dump(item,f,ensure_ascii=False,indent=2)


def append(path, item):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(item,ensure_ascii=False)+"\n")


def freeze_base():
    if sha(BASE) != PINS[BASE]:
        raise ValueError("baseline changed")
    model = Model().eval()
    model.guard.load_state_dict(torch.load(BASE,map_location="cpu",weights_only=True))
    return model


def run_episode(row, model, mode, rng=None):
    level = Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    scene = Environment(level)
    actor = Policy(model,mode)
    moves, changes, events, samples = [],0,[],[]
    causes = Counter()
    evidence = []
    while scene.status is Status.RUNNING:
        view = BlindView.observe(scene.view)
        f,prior,mask,base,motif,why = actor.encode(view)
        causes[why] += 1
        if rng is None:
            a = MOVES.index(actor(view))
        elif mask.sum() == 1:
            a = base
        else:
            args = [torch.as_tensor(z,device="cuda") for z in (f,prior,mask)]
            with torch.no_grad():
                probabilities = torch.softmax(model(*args)/.7,dim=-1).cpu().numpy().astype(float)
            a = int(rng.choice(8,p=probabilities/probabilities.sum()))
            samples.append((f,prior,mask,a,scene.steps))
        moves.append(str(a))
        changes += a != base
        if motif is not None:
            events.append(dict(t=scene.steps,kind=motif.kind,axis=motif.axis,frame=motif.frame,
                               coordinates=view.position, options=len(motif.options), base=base, move=a,
                               choices=int(mask.sum())))
            evidence.append((view.memory,motif))
        scene.step(MOVES[a])
    actual = np.frombuffer("".join(level.grid).encode("ascii"),np.uint8)
    h,w = len(level.grid),len(level.grid[0])
    memo = {}
    for event,key in zip(events,evidence):
        if key not in memo:
            memory,motif = key
            unknown = np.frombuffer("".join(memory).encode("ascii"),np.uint8)==ord("?")
            unknown[level.goal[1]*w+level.goal[0]] = False
            correct = predicted = 0
            for k in range(8):
                roads,walls = motif.options[(2*k+1)*len(motif.options)//16]
                for indices,wall in ((roads,False),(walls,True)):
                    idx = np.array(indices,dtype=int)
                    idx = idx[unknown[idx]]
                    correct += int(((actual[idx]==ord("#"))==wall).sum())
                    predicted += len(idx)
            rim = np.ones((h,w),bool)
            rim[1:-1,1:-1] = False
            border = rim.ravel() & unknown & bool(motif.frame)
            memo[key] = dict(correct=correct,predicted=predicted,frame_correct=int((actual[border]==ord("#")).sum()),
                             frame_predicted=int(border.sum()))
        event.update(memo[key])
    return (dict(name=row["name"],family=row["family"],status=scene.status.name,
                 success=int(scene.status is Status.SUCCESS),steps=scene.steps,refuels=scene.refuels,
                 repairs=scene.repairs,moves="".join(moves),changed=changes,events=events,causes=causes,
                 reward=int(scene.status is Status.SUCCESS)-.001*min(scene.steps,200)), samples)


def compare(records, reference):
    wins = [r for r in records if r["success"]]
    families = {}
    for r in records:
        f = families.setdefault(r["family"],dict(maps=0,wins=0,stops=Counter(),activated=0,
                                wrong_family=0,changed=0,correct_cells=0,predicted_cells=0,gained=[],lost=[]))
        f["maps"] += 1
        f["wins"] += r["success"]
        f["stops"][r["status"]] += 1
        f["changed"] += r["changed"]
        f["activated"] += len(r["events"])
        f["wrong_family"] += sum(e["kind"] != r["family"] for e in r["events"])
        f["correct_cells"] += sum(e["correct"] for e in r["events"])
        f["predicted_cells"] += sum(e["predicted"] for e in r["events"])
        if reference is not None:
            old = reference[r["name"]]["success"]
            if old != r["success"]:
                f["gained" if r["success"] else "lost"].append(r["name"])
    return dict(maps=len(records),score=len(wins),successful_steps=sum(r["steps"] for r in wins),families=families)


def evaluate(out,model,mode,tag,ref):
    results = []
    for row in read(DEV):
        r,_ = run_episode(row,model,mode)
        append(out/f"{tag}.jsonl",r)
        if mode == "off":
            old = ref[r["name"]]
            assert all(old[k]==r[k] for k in ("moves","status","steps","refuels","repairs")), r["name"]
        results.append(r)
    result = compare(results,ref)
    dump(out/f"{tag}-summary.json",result)
    return results


def panel(out, model):
    bank = read(TRAIN)
    families = sorted({r["family"] for r in bank})
    chosen = []
    for family in families:
        group = [r for r in bank if r["family"] == family]
        chosen.extend(sorted(group,key=lambda r:hashlib.sha256(("57002/"+r["name"]).encode()).digest())[:40])
    records = []
    for row in chosen:
        r,_ = run_episode(row,model,"structured")
        append(out/"panel.jsonl",r)
        records.append(r)
    active = [r["name"] for r in records if any(e["choices"]>1 for e in r["events"])]
    dump(out/"eligible.json",active)
    dump(out/"summary.json",compare(records,None))


def training(out,model,tag):
    eligible = set(json.loads((RUN/"GR02d/eligible.json").read_bytes()))
    if not eligible:
        dump(out/"stop.json",dict(reason="empty_panel"))
        return
    panel_refs = {r["name"]:r for r in read(RUN/"GR02d/panel.jsonl") if r["name"] in eligible}
    bank = [r for r in read(TRAIN) if r["name"] in eligible]
    groups = {f:[r for r in bank if r["family"]==f] for f in sorted({r["family"] for r in bank})}
    model.head.cuda()
    opt = torch.optim.Adam(model.head.parameters(),lr=.004)
    rng = np.random.default_rng(57003)
    before = 0
    if tag == "GR02t":
        saved = torch.load(RUN/"GR02p/continue.pt",map_location="cpu",weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        rng.bit_generator.state = saved["rng"]
        before = saved["batch"]
    for batch in range(before+1, 5 if tag=="GR02p" else 25):
        opt.zero_grad()
        start = torch.cat([p.detach().flatten() for p in model.head.parameters()]).clone()
        probes = []
        for i in range(8):
            family = rng.choice(list(groups))
            row = groups[family][int(rng.integers(len(groups[family])))]
            control = panel_refs[row["name"]]
            r,samples = run_episode(row,model,"structured",rng)
            advantage = r["reward"]-control["reward"]
            append(out/"episodes.jsonl",dict(batch=batch,item=i,control_reward=control["reward"],
                                              advantage=advantage,**r))
            if not samples:
                continue
            features,prior,mask,actions,times = [torch.as_tensor(np.stack(z),device="cuda") for z in zip(*samples)]
            logits = model(features,prior,mask)/.7
            selected = logits.log_softmax(-1).gather(1,actions[:,None])
            (-advantage*selected.sum()/8).backward()
            probes.append((features,prior,mask,logits.detach().softmax(-1),times,row["name"]))
        norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(),1.).item()
        opt.step()
        with torch.no_grad():
            end = torch.cat([p.flatten() for p in model.head.parameters()])
            delta = (end-start).abs().max().item()
            move_delta = 0.
            witness = None
            for f,p,m,old,times,name in probes:
                new = (model(f,p,m)/.7).softmax(-1)
                diff = (new-old).abs()
                j,a = divmod(int(diff.argmax()),8)
                if diff[j,a].item() > move_delta:
                    move_delta = diff[j,a].item()
                    witness = dict(name=name,t=int(times[j]),action=a,p_before=old[j,a].item(),p_after=new[j,a].item())
        append(out/"updates.jsonl",dict(batch=batch,weight_delta=delta,probability_delta=move_delta,
                                        probe=witness,gradient_norm=norm,eligible_families=len(groups),
                                        peak_reserved=torch.cuda.max_memory_reserved(),device=str(end.device)))
        if tag=="GR02p" and min(delta,move_delta)>1e-7:
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,batch=batch),
                       out/"continue.pt")
            return
        if batch in (8,16,24):
            torch.save(model.state_dict(),out/f"step-{batch:02}.pt")
    if tag=="GR02p":
        dump(out/"stop.json",dict(reason="no_verified_physical_update"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("GR-MATH","GR00","GR01","GR02d","GR02p","GR02t","GR03"))
    tag = parser.parse_args().phase
    out = RUN/tag
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"start.json",dict(phase=tag,utc=datetime.now(timezone.utc).isoformat(),torch=torch.__version__,
         numpy=np.__version__,threads=1,protocol=sha(HERE/"protocol.md"),
         source={p.name:sha(p) for p in HERE.glob("*.py")},inputs={p.name:h for p,h in PINS.items()}))
    torch.manual_seed(57003)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = freeze_base()
    if tag == "GR-MATH":
        from math_checks import fixtures
        dump(out/"result.json",fixtures())
    elif tag == "GR02d":
        panel(out,model)
    elif tag in ("GR02p","GR02t"):
        training(out,model,tag)
    else:
        refs = {r["name"]:r for r in read(REF)}
        if tag == "GR00":
            evaluate(out,model,"off","g05",refs)
        elif tag == "GR01":
            torch.save(model.state_dict(),out/"initial.pt")
            evaluate(out,model,"structured","structured",refs)
            evaluate(out,model,"independent","independent",refs)
        else:
            control = {r["name"]:r for r in read(RUN/"GR01/structured.jsonl")}
            ranks = []
            for b in (8,16,24):
                weights = RUN/"GR02t"/f"step-{b:02}.pt"
                model.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"))
                records = evaluate(out,model,"structured",f"rl-{b:02}",refs)
                diff = compare(records,control)
                dump(out/f"rl-{b:02}-vs-initial.json",diff)
                ranks.append((-diff["score"],diff["successful_steps"],b,sha(weights)))
            score,length,b,weight_sha = min(ranks)
            dump(out/"selection.json",dict(batch=b,score=-score,successful_steps=length,weight_sha256=weight_sha))


if __name__ == "__main__":
    main()
