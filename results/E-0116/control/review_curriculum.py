"""E-0116. Evidence for the four i-ordered stages on the chosen D model.

Deck verification rebuilds learn eligibility and all schedule permutations.
Adaptation verifies the lane's D receipt and decision, task assignments, physical
records, replayable noise, accumulation counters and logical states on the CPU.
No policy, training, monitor or holdout code. No independent gradient replay.
"""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import types

CONTROL = Path(__file__).absolute().parent
PRACTICE_REVIEW = "01769897f683600fd7f75a6d78258cd977d820ebcd24641e3859193a33ebe4ae"
REVISION = "96687242832d2d599b1bfb6ef2edc6503c82982a228f46bb0f4d6b9582c68b2f"
LENS = {"i":[577,577,577,900]}


def support():
    p = CONTROL/"review_practice.py"
    if (p.resolve()!=p or p.stat().st_nlink!=1 or
            any(q.is_symlink() or q.is_junction() for q in (p,*p.parents))):
        raise ValueError("reviewer path")
    src = p.read_bytes()
    if hashlib.sha256(src).hexdigest()!=PRACTICE_REVIEW:
        raise ValueError("practice reviewer drift")
    mod = types.ModuleType("review_practice")
    mod.__file__ = str(p)
    exec(compile(src,str(p),"exec"),mod.__dict__)
    return mod


pc = support()
b, need, same, pack = pc.b, pc.need, pc.same, pc.pack


def sha(obj):
    return b.digest(pack(obj))


def shortest(world, a, goal, fuel, health, disabled=""):
    # Independent resource BFS retaining only nondominated resource pairs per parity.
    frontier = defaultdict(list)
    frontier[a,0].append((fuel,health))
    q = deque([(a,0,fuel,health)])
    cap = 8*world.w*world.h
    while q:
        p,time,f,hp = q.popleft()
        t = time+1
        if t>cap:
            break
        for v in world.links[p].values():
            if v==goal:
                return t
            cell = world.cells[v]
            u = 100 if cell=="F" and "F" not in disabled else f-1
            w = 100 if cell=="R" and "R" not in disabled else hp-int(t%2==0)
            if min(u,w)<=0:
                continue
            past = frontier[v,t%2]
            if any(x>=u and y>=w for x,y in past):
                continue
            frontier[v,t%2] = [(x,y) for x,y in past if x>u or y>w]+[(u,w)]
            q.append((v,t,u,w))
    return None


def category(task):
    if task["direct"]<=min(task["fuel"],2*task["health"]):
        return "optional"
    return "detour" if task["length"]>task["direct"] else "on_path"


def approach(world):
    distances = world.distance([world.goal])
    types = []
    for k,bound in (("F",world.fuel),("R",2*world.health)):
        if world.direct[world.goal]<=bound:
            continue
        near = world.fields["FR".index(k)]
        candidates = []
        for j,(lo,hi) in enumerate([(1,3),(4,8),(9,16)]):
            eligible = [v for v,cell in world.cells.items() if cell=="." and v not in (world.start,world.goal)
                        and distances.get(v,0)>bound and lo<=near.get(v,0)<=min(bound,hi)]
            random.Random(b.seed("approach",k,f"{world.name}.{j}")).shuffle(eligible)
            for pos in eligible:
                length = shortest(world,pos,world.goal,world.fuel,world.health)
                if length is None:
                    continue
                task = dict(source=world.name,mode="approach-"+k,a=pos,b=world.goal,station=None,
                            direct=distances[pos],length=length,fuel=world.fuel,health=world.health)
                candidates.append((task,near[pos]))
                break
            if len(candidates)!=j+1:
                break
        if len(candidates)==3:
            types.append((b.seed("approach","type",world.name+"."+k),k,candidates))
    if types:
        _,k,candidates = min(types,key=lambda record:record[0])
        for t,_ in candidates:
            need(shortest(world,t["a"],t["b"],t["fuel"],t["health"],k) is None,"optional service")
        return k,candidates


def orders(tag):
    groups = []
    lo = 0
    for j,n in enumerate(LENS[tag]):
        row = list(range(lo,lo+n))
        seed = b.seed(tag,"order",j) if j+1<len(LENS[tag]) else b.seed("curriculum","native")
        random.Random(seed).shuffle(row)
        groups.append(row)
        lo += n
    pool = [uid for row in groups[:-1] for uid in row]
    random.Random(b.seed(tag,"mixed")).shuffle(pool)
    width = LENS[tag][0]
    mixed = [pool[i:i+width] for i in range(0,len(pool),width)] + [groups[-1]]
    need(mixed!=groups and sorted(sum(mixed,[]))==list(range(lo)), "deck construction")
    return dict(original=groups,ordered=groups,mixed=mixed)


def deck_files(work,tag,digest,reviewer):
    arm = "deck-"+tag
    d = b.path(work/"runs"/arm)
    need({p.name for p in d.iterdir()}=={"decks.json","evidence.json","rows.json"}, "deck files")
    info = b.record(d/"evidence.json",digest)
    rows = b.record(d/"rows.json",info["rows"])
    draws = b.record(d/"decks.json",info["decks"])
    same(draws,orders(tag),"draw orders")
    sizes = LENS[tag]
    need(sum(sizes)==len(rows),"deck size")
    expected = dict(code=REVISION,learn=pc.LEARN,tag=tag,sizes=sizes,seed=96203,counts=info["counts"],
                    groups=len(rows),rides=len(rows)*8,waves=sum(math.ceil(n/32) for n in sizes),
                    rows=sha(rows),decks=sha(draws))
    same(info,expected,"deck identity")
    verdict = dict(lane=work.name, arm=arm, index=1, verdict="pass", code=REVISION, learn=pc.LEARN,
                   evidence=digest, reviewer_sha=reviewer, manifest=expected)
    return rows,draws,verdict


def deck_check(work,args):
    tag = args.tag
    rows,_,verdict = deck_files(work,tag,args.deck,args.checker)
    base = b.record(work/"data/learn/rows.json",pc.LEARN)
    source = {r["name"]:r for r in base}
    need(len(source)==len(base)==900,"learn coverage")
    triples,report = [],[]
    for i,r in enumerate(base,start=len(rows)-900):
        w = pc.World(r)
        same(rows[i],dict(task=w.task(w.goal),source=w.name,stage=len(LENS[tag])-1,
                          uid=i,required="",proof={}), "native task")
        bundle = approach(w)
        if bundle:
            triples.append(bundle)
    need(len(triples)==577,"eligibility")
    offset = 0
    for phase,n in enumerate(LENS[tag][:-1]):
        stats = Counter()
        maps,unique = set(),set()
        for j in range(n):
            idx = offset+j
            row = rows[idx]
            k, trio = triples[j]
            t,d = trio[phase]
            proof = dict(distance=d,category=category(t),witness=t["length"])
            same(row,dict(stage=phase,uid=idx,source=t["source"],required=k,task=t,proof=proof),
                 "exercise identity")
            maps.add(t["source"])
            unique.add(sha(t))
            stats[k] += 1
            stats[proof["category"]] += 1
            stats["witness_steps"] += proof["witness"]
        need(len(unique)==n,"duplicate exercise")
        report.append(dict(stats,n=n,unique_maps=len(maps)))
        offset += n
    same(report,verdict["manifest"]["counts"],"geometry counts")
    return verdict


def read_item(folder):
    need(b.path(folder).is_dir() and re.fullmatch("[0-9a-f]{32}",folder.name),"attempt")
    need({p.name for p in folder.iterdir()}==b.FILES|{"COMMIT","meta.json"},"attempt completeness")
    seal = b.record(folder/"COMMIT")
    meta = b.record(folder/"meta.json",seal["meta"])
    need(b.integer(meta["index"],1) and b.is_sha(seal["meta"]),"number")
    same(seal,dict(index=meta["index"],meta=sha(meta)),"committed receipt")
    need(set(meta["files"])==b.FILES and set(meta["parts"])==b.PARTS and
         all(b.is_sha(x) for x in (*meta["files"].values(),*meta["parts"].values())),"receipt fields")
    for filename,digest in meta["files"].items():
        b.raw(folder/filename,digest)
    report = b.record(folder/"report.json",meta["files"]["report.json"])
    same((report["index"],report["counts"]), (meta["index"],meta["counts"]), "report header")
    return folder,meta,report


def marker(work,arm,checker,reg,previous,entry,code):
    _,meta,_ = entry
    return dict(lane=work.name,arm=arm,index=meta["index"],code=code,reviewer_sha=checker,
                registration=reg,parent=meta["parent"],prior_gate=previous,verdict="pass",
                counts=meta["counts"],model=meta["parts"]["model"],meta=sha(meta))


def chain(work,arm,checker,reg,n,approved,*,last_meta=None):
    root = work/"runs"/arm
    cfg = b.record(root/"registration.json",reg)
    code = pc.PRACTICE if arm=="d-exits" else REVISION
    need(cfg["code"]==code and cfg["arm"]==arm and cfg["checker"]==checker and cfg["learn"]==pc.LEARN
         and cfg["seed"]==96203 and cfg["architecture"] in ("d4","direction"), "run binding")
    attempts = b.path(root/"attempts")
    entries = [read_item(folder) for folder in attempts.iterdir() if b.path(folder/"COMMIT").is_file()]
    entries.sort(key=lambda e:e[1]["index"])
    need(len(entries)==n, "checkpoint count")
    prev, parent = None,reg
    for i,entry in enumerate(entries,1):
        _,meta,_ = entry
        same([meta["index"],meta["registration"],meta["parent"]],[i,reg,parent],"checkpoint chain")
        if i==n and last_meta is not None:
            need(sha(meta)==last_meta,"new submission")
        else:
            p = work/"gates"/arm/f"{i:04d}.json"
            g = b.record(p)
            expected = marker(work,arm,checker,reg,prev,entry,code)
            same({k:g[k] for k in expected},expected,"previous authorization")
            prev = sha(g)
        parent = sha(meta)
    need(prev==approved,"prior authorization anchor")
    return cfg,entries


def chosen(lane, cfg, gate, receipt):
    parent = cfg["parent"]
    pc.decision_record(receipt, lane, parent)
    need(sha(receipt)==cfg["decision"] and cfg["judge"]==pc.CHOICE, "choice signature")
    need(set(parent)=={"arm","gate","index","registration","meta","model","counts"} and
         all(b.is_sha(parent[k]) for k in ("registration","gate","meta","model")), "course signature")
    need(parent["arm"] in pc.ORIGINS and parent["index"]==54 and
         [parent["counts"][k] for k in ("waves","groups","rides")]==[432,13824,110592],
         "course bounds")
    arch = pc.ORIGINS[parent["arm"]]
    need(cfg["architecture"]==arch and cfg["initial"]["model"]==parent["model"],"D initialization")
    expected = dict(source=parent, decision=cfg["decision"], judge=pc.CHOICE,
                    learn=pc.LEARN, bank=cfg["approved"], counts=dict(examples=65536,updates=512))
    same({k:gate[k] for k in expected},expected,"D gate origin")
    return arch


def root_binding(work, arm, reg, gate):
    need(arm=="d-exits", "D parent required")
    cfg, entries = chain(work, arm, PRACTICE_REVIEW, reg, 1, gate)
    entry, = entries
    _, m, report = entry
    signed = b.record(work/"gates"/arm/"0001.json",gate)
    need(all(b.is_sha(cfg[k]) for k in ("decision","bank_registration","evidence","approved")),
         "D evidence pins")
    receipt = b.record(work/"gates"/"choice-a"/"0001.json", cfg["decision"])
    arch = chosen(work.name,cfg,signed,receipt)
    spec = dict(arm=arm, code=pc.PRACTICE, learn=pc.LEARN, seed=96203, architecture=arch,
                parent=receipt["parent"], bank_registration=cfg["bank_registration"], evidence=cfg["evidence"],
                decision=sha(receipt), judge=pc.CHOICE, approved=cfg["approved"], initial=cfg["initial"],
                cuda=cfg["cuda"], checker=PRACTICE_REVIEW, steps=512, batch=128, lr=.0002, clip=1)
    same(cfg,spec,"D registration")
    need(set(cfg["initial"])==b.PARTS and all(map(b.is_sha,cfg["initial"].values())), "D initial state")
    draws = b.read_waves(entry)
    need(len(draws)==512 and all(len(r["draw"])==128 and b.is_sha(r["common"]) for r in draws),
         "D sample budget")
    same([signed["files"], signed["report"], signed["common"]],
         [m["files"],report,sha([r["common"] for r in draws])], "D approved data")
    need(cfg["initial"]["model"]!=m["parts"]["model"] and
         report["examples"]==dict(plain=32768,extra=32768) and report["stats"]["marked"]==16384 and
         report["positive"]>0, "D fit accounting")
    binding = dict(arm=arm,registration=reg,gate=gate,index=1,meta=sha(m),
                   model=m["parts"]["model"],counts=m["counts"])
    return binding,cfg,entry


def wave_check(w,tag,shuffle):
    import numpy as np
    rows,votes,states = [],[],[]
    for g in w["groups"]:
        observations = g["rides"]
        b.check_task(g["task"])
        need(len(observations)==8,"width")
        if len({r["actual_return"] for r in observations})>1:
            votes.append(sum(r["steps"] for r in observations))
        uid = g["issued"]["ordinal"]
        for j,r in enumerate(observations):
            b.ride_check(g["task"],r)
            generator = np.random.Generator(np.random.PCG64(b.seed(tag,"action",f"{uid}.{j}")))
            generator.gumbel(size=(r["steps"],8))
            states.append(generator.bit_generator.state)
        rows.extend(observations)
    need(sha(states)==w["noise"],"action RNG")
    need(set(w)=={"groups","stats","noise"}, "wave fields")
    stats = w["stats"]
    steps = sum(r["steps"] for r in rows)
    updates = 2 if votes else 0
    used = sum(votes)
    common = {"informative","used","transitions","updates","nonzero","max_grad","clipped",
              "loss","initial_logp_error","checked"}
    need(set(stats)==(common|{"first_grad"} if votes else common), "wave statistic fields")
    same([stats[k] for k in ("informative","used","transitions","updates")],
         [len(votes),used,steps,updates],"accumulation")
    need(b.integer(stats["nonzero"]) and stats["nonzero"]<=updates and
         0<=stats["clipped"]<=1 and stats["max_grad"]>=0 and math.isfinite(stats["loss"]),"gradient")
    if votes:
        need(0<=stats["initial_logp_error"]<2e-4 and b.is_sha(stats["first_grad"])
             and b.integer(stats["checked"],1) and stats["checked"]<=steps,"log probability")
        places = list(range(used))
        shuffle.shuffle(places)
        shuffle.shuffle(places)
    else:
        need(all(stats[k]==0 for k in ("initial_logp_error","checked","clipped","max_grad","loss"))
             and "first_grad" not in stats,"flat wave")
    return rows,updates,len(votes),stats["nonzero"]


def phase_state(tag,schedule,j,counters,shuffle):
    return dict(counts=dict(counters),queue=dict(phase=j,remaining=schedule[j:]),
                shuffle=shuffle.getstate(),actions=dict(seed=96203,comparison=tag,
                next_group=counters["groups"],next_phase=j,order=sha(schedule),algorithm="PCG64.Gumbel"))


def expected_state(keys):
    return {k:b.logical(v) for k,v in keys.items()}


def check_phase(entry,tag,mode,schedule,j,rows,library,shuffle,counters):
    assignments = schedule[j]
    n = len(assignments)
    payload = b.read_waves(entry)
    need(len(payload)==math.ceil(n/32),"wave count")
    samples = []
    signals = gradients = 0
    for wave,offset in zip(payload,range(0,n,32),strict=True):
        part = assignments[offset:offset+32]
        for g,uid in zip(wave["groups"],part,strict=True):
            q = rows[uid]
            need(mode=="ordered" and q["uid"]==uid and q["stage"]==j, "wrong assignment")
            expected_task = q["task"]
            same(g["task"],expected_task,"issued task")
            same(g["issued"],dict(ordinal=uid,request=mode,stage=q["stage"],
                 required=q["required"],scheduled=sha(q["task"])), "order identity")
            board = library.board(q["source"])
            for ride in g["rides"]:
                board.physical(expected_task,ride)
        rides,updates,signal,gradient = wave_check(wave,tag,shuffle)
        signals += signal
        gradients += gradient
        counters.update(waves=1,groups=len(part),rides=len(rides),updates=updates,
                        steps=sum(r["steps"] for r in rides))
        samples.extend(rides)
    need(counters["groups"]==sum(LENS[tag][:j+1]) and counters["rides"]==8*counters["groups"],
         "cumulative exposure")
    same(entry[1]["counts"],counters,"reconstructed clock")
    expected = dict(index=j+1,stage=j+1,counts=dict(counters),summary=b.summary(samples),
                    signals=signals,gradients=gradients)
    same(entry[2],expected,"stage statistics")
    return signals,gradients


def adapt(work,args):
    import torch
    need(not torch.cuda.is_initialized(),"CPU only")
    torch.set_num_threads(1)
    tag,mode = args.arm.split("-")
    i = args.index
    need(args.arm=="i-ordered" and args.origin=="d-exits" and 1<=i<=4 and args.nomination=="-",
         "phase selection")
    binding,base_cfg,source = root_binding(work,args.origin,args.parent_reg,args.parent_gate)
    arch = base_cfg["architecture"]
    rows,decks,approval = deck_files(work,tag,args.deck,args.checker)
    same(b.record(work/"gates"/("deck-"+tag)/"0001.json",args.deck_gate),approval,"deck approval")
    prior = None if args.prior=="-" else args.prior
    cfg,records = chain(work,args.arm,args.checker,args.registration,i,prior,last_meta=args.meta)
    expected = dict(code=REVISION,seed=96203,architecture=arch,arm=args.arm,parent=binding,
                    nomination=args.nomination,deck=args.deck,seal=args.deck_gate,learn=pc.LEARN,
                    initial=cfg["initial"],checker=args.checker,sizes=LENS[tag],cuda=base_cfg["cuda"],
                    temperature=.8,lr=.000025,width=8,mode=mode,accumulate=True,epochs=2)
    same(cfg,expected,"schedule registration")
    before = b.load_state(source)
    current = b.load_state(records[-1])
    b.check_net(before["model"],arch)
    b.check_state(before,base_cfg["initial"],{"rate":.0002},True,torch,arch,512)
    need(list(current["model"])==list(before["model"]) and
         all(v.shape==before["model"][k].shape for k,v in current["model"].items()),
         "layer layout")
    order = decks[mode]
    shuffle = random.Random(b.seed(tag,"permute"))
    counters = Counter(dict.fromkeys(b.COUNTS,0))
    blank = dict(state={},param_groups=current["adam"]["param_groups"])
    init = phase_state(tag,order,0,counters,shuffle)
    hashes = dict(expected_state(init),model=binding["model"],adam=b.logical(blank))
    hashes["global"] = base_cfg["initial"]["global"]
    same(hashes,cfg["initial"],"initialization")
    library = b.Library(b.record(work/"data/learn/rows.json",pc.LEARN))
    need(len(library.names)==900, "learn roster")
    for j,entry in enumerate(records):
        previous = counters["updates"]
        signals,nonzero = check_phase(entry,tag,mode,order,j,rows,library,shuffle,counters)
        expected_parts = expected_state(phase_state(tag,order,j+1,counters,shuffle))
        parts = entry[1]["parts"]
        same({k:parts[k] for k in expected_parts}, expected_parts, "generator state")
        need(parts["global"]==hashes["global"], "unexpected global RNG")
        if counters["updates"]==previous:
            same([parts[k] for k in ("model","adam")],[hashes[k] for k in ("model","adam")],
                 "flat phase movement")
        if nonzero:
            need(hashes["model"]!=parts["model"], "ineffective update")
        if j==i-1:
            b.check_state(current,hashes,{"rate":.000025,"stage":1},nonzero,torch,
                          arch,counters["updates"]-previous)
        hashes = parts
    need(not torch.cuda.is_initialized(), "unexpected CUDA")
    accepted = marker(work,args.arm,args.checker,args.registration,prior,records[-1],REVISION)
    return dict(accepted,source=binding,learn=pc.LEARN,deck_gate=args.deck_gate,stage=i,
                signals=signals,nonzero=nonzero,wins=records[-1][2]["summary"]["success"],
                decision=base_cfg["decision"],judge=base_cfg["judge"],architecture=arch)


def synthetic():
    import numpy as np
    serialized = orders("i")
    need(serialized["ordered"][-1]==serialized["mixed"][-1] and
         sum(math.ceil(n/32) for n in LENS["i"])==86 and sum(LENS["i"])==2631,"wave budget")
    row = dict(name="approach",grid=["A.........F................B"],fuel=10,health=100)
    w = pc.World(row)
    selected = approach(w)
    need(selected is not None and selected[0]=="F","approach bands")
    for (lo,hi),(t,d) in zip(((1,3),(4,8),(9,16)),selected[1],strict=True):
        need(lo<=d<=hi and shortest(w,t["a"],t["b"],10,100,"F") is None,"approach proof")
    task = dict(source="one",mode="short",a=[0,0],b=[1,0],station=None,
                fuel=1,health=10,length=1,direct=1)
    win = dict(commands="1",steps=1,diagonal=0,success=True,status="SUCCESS",bumps=0,repeats=0,
               services=[],refuels=0,repairs=0,actual_return=1.)
    lose = dict(win,commands="0",bumps=1,success=False,status="EMPTY",actual_return=0.)
    states = []
    for j in range(8):
        rng = np.random.Generator(np.random.PCG64(b.seed("i","action",f"42.{j}")))
        rng.gumbel(size=8)
        states.append(rng.bit_generator.state)
    group = dict(issued={"ordinal":42},task=task,rides=[win,lose]*4)
    stats = dict(used=8,transitions=8,informative=1,updates=2,nonzero=2,max_grad=.1,loss=0.,
                 checked=2,initial_logp_error=0.,clipped=0.,first_grad="f"*64)
    item = dict(groups=[group],stats=stats,noise=sha(states))
    need(wave_check(item,"i",random.Random(0))[1:]==(2,1,2),"partial wave")
    try:
        wave_check(dict(item,noise="0"*64),"i",random.Random(0))
    except ValueError:
        pass
    else:
        raise ValueError("unverified noise")
    # Synthetic D receipt in each architecture. No numerical rank is carried into I.
    rejected = 0

    def reject(f,*args):
        nonlocal rejected
        try:
            f(*args)
        except (ValueError,TypeError,KeyError,IndexError):
            rejected += 1
        else:
            raise RuntimeError("negative accepted")

    for arm,arch in (("equal54","d4"),("a54","direction")):
        parent = dict(arm=arm,index=54,model=sha(arm),gate=sha(arch),registration=sha(["reg",arm]),
                      meta=sha(["meta",arm]),counts=dict(waves=432,groups=13824,rides=110592))
        receipt = dict(arm="choice-a",lane="alpha",index=1,verdict="pass",code=pc.COURSE,
                       parent=parent,reviewer_sha=pc.CHOICE)
        cfg = dict(parent=parent, architecture=arch, decision=sha(receipt), judge=pc.CHOICE,
                   initial=dict(model=parent["model"]),approved=sha("bank"))
        gate = dict(source=parent,decision=cfg["decision"],judge=pc.CHOICE,learn=pc.LEARN,
                    bank=cfg["approved"],counts=dict(examples=65536,updates=512))
        need(chosen("alpha",cfg,gate,receipt)==arch, "architecture selection")
        reject(chosen,"beta",cfg,gate,receipt)
        for key,val in (("judge",REVISION),("decision",sha("other")),("source",dict(parent,index=53)),
                        ("bank",parent["gate"]),("learn",parent["model"]),("counts",dict(examples=65536,updates=511))):
            reject(chosen,"alpha",cfg,dict(gate,**{key:val}),receipt)
        for key,val in (("architecture","d4" if arch=="direction" else "direction"),
                        ("initial",dict(model=sha("x"))),("decision",sha("other")),("judge",REVISION)):
            reject(chosen,"alpha",dict(cfg,**{key:val}),gate,receipt)
    reject(wave_check,dict(item,stats=dict(stats,updates=1)),"i",random.Random(0))
    reject(wave_check,dict(item,stats=dict(stats,used=7)),"i",random.Random(0))
    reject(wave_check,dict(item,stats=dict(stats,checked=9)),"i",random.Random(0))
    uniform = dict(group,rides=[lose]*8)
    blank = dict(used=0,transitions=8,informative=0,updates=0,nonzero=0,max_grad=0.,loss=0.,
                 checked=0,initial_logp_error=0.,clipped=0.)
    flat = dict(groups=[uniform],stats=blank,noise=sha(states))
    need(wave_check(flat,"i",random.Random(0))[1:]==(0,0,0), "flat wave")
    reject(wave_check,dict(flat,stats=dict(blank,first_grad=sha(0))),"i",random.Random(0))
    reject(wave_check,dict(flat,stats=dict(blank,updates=2)),"i",random.Random(0))
    rejected += 1  # corrupted noise rejected above
    print("SYNTHETIC",sha(orders("i")),"waves",86,"rejected",rejected)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode and __debug__,"use -I -B")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if sys.argv[1:]==["--synthetic"]:
        synthetic()
        return
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    commands = cli.add_subparsers(dest="mode",required=True)
    actions = {"deck":deck_check,"adapt":adapt}
    for mode in actions:
        command = commands.add_parser(mode,allow_abbrev=False)
        command.add_argument("lane",choices=("alpha","beta"))
        command.add_argument("code")
        command.add_argument("checker")
        if mode=="deck":
            command.add_argument("tag",choices=("i",))
            command.add_argument("deck")
        elif mode=="adapt":
            command.add_argument("arm",choices=("i-ordered",))
            command.add_argument("index",type=int,choices=(1,2,3,4))
            command.add_argument("origin",choices=("d-exits",))
            for k in ("parent_reg","parent_gate","nomination","deck","deck_gate","registration","prior","meta"):
                command.add_argument(k)
        command.add_argument("--publish",action="store_true")
    args = cli.parse_args()
    for k,v in vars(args).items():
        if k in ("mode","lane","index","arm","tag","origin","publish"):
            continue
        if k in ("prior","nomination") and v=="-":
            continue
        need(b.is_sha(v),"checksum")
    need(args.code==REVISION and b.digest(b.raw(Path(__file__).absolute()))==args.checker,"revision")
    need(CONTROL.name=="control" and b.ROOT.name=="E-0116", "verifier location")
    work = b.path(b.ROOT/"exec"/args.lane)
    b.raw(CONTROL/"review_stage.py",pc.STAGE)
    b.raw(CONTROL/"review_choice.py",pc.CHOICE)
    pc.pin(work,"r010",pc.COURSE)
    pc.pin(work,"r011",pc.PRACTICE)
    pc.pin(work,"r012",REVISION)
    result = actions[args.mode](work,args)
    doc = pack(result)
    out = work/"gates"/result["arm"]/f"{result['index']:04d}.json"
    b.raw(Path(__file__).absolute(),args.checker)
    b.raw(CONTROL/"review_practice.py",PRACTICE_REVIEW)
    if args.publish:
        b.publish(out,doc)
    print("APPROVED" if args.publish else "VERIFIED",b.digest(doc),doc.decode(),flush=True)


if __name__=="__main__":
    main()
