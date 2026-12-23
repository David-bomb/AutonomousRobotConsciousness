"""E-0116 independent D-exits evidence checks, isolated CPU, no policy or training imports.

bank: rebuild plain winners and achieved goals of the selected course. No forks.
fit: check the approved bank, reproduce all draws and check the sealed CPU state.
No imports of the model, trainer or simulator. No numerical replay of gradient updates.
Only --publish creates a gate, and never replaces an existing one.
"""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import types
import zlib

COURSE = "6066a28d3f3e58e98ad3479d8de614d3c9745b8ab823b1b6eab311654db6340b"
PRACTICE = "834747fe79628d1011af4d2f9571e2dfd7bf447a89bf036c6a2bbae8de4d7560"
LEARN = "28aef39c080e39114651844303446747316276613b9d6775bba3a21426a66354"
BLOCK = "2a3c31ffe79b97f08cfb8afe5a83073a30128b1ed00ab9a5d71242999a343336"
STAGE = "2947c673d1caf02e94dc3596b7a98095aa3bd1c501f935980d393a50af58dc15"
CHOICE = "32765a9638a548d09c7e5e65fd813a388713d2773a482e8b5b312eff46ad9a9a"
ORIGINS = {"a54":"direction", "equal54":"d4"}
STEPS = ((0,-1), (1,0), (0,1), (-1,0), (1,-1), (1,1), (-1,1), (-1,-1))
CONTROL = Path(__file__).absolute().parent


def support():
    path = CONTROL / "review_block.py"
    if (path.resolve()!=path or path.stat().st_nlink!=1 or
            any(p.is_symlink() or p.is_junction() for p in (path, *path.parents))):
        raise ValueError("reviewer path")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != BLOCK:
        raise ValueError("block verifier drift")
    mod = types.ModuleType("review_block")
    mod.__file__ = str(path)
    exec(compile(data, str(path), "exec"), mod.__dict__)
    return mod


b = support()
need, same, pack = b.require, b.same, b.pack


def pin(work, version, expected):
    d = work / "code" / version
    binding = json.loads(b.raw(d/"pin.json", expected))
    files = binding["files"]
    need({p.relative_to(d).as_posix() for p in d.rglob("*") if b.path(p).is_file()} ==
         set(files) | {"pin.json"}, "code inventory")
    for f, h in files.items():
        need((d/f).is_relative_to(d) and b.is_sha(h), "source name")
        b.raw(d/f, h)


def course(work, args):
    root, reg, last = args.origin, args.course_reg, args.course_gate
    d = work / "runs" / root
    cfg = b.record(d/"registration.json", reg)
    expected = dict(arm=root, code=COURSE, checker=BLOCK, learn=LEARN, seed=96203,
                    plan=b.plan(False,root), mode="adaptive", architecture=ORIGINS[root])
    same({k:cfg[k] for k in expected}, expected, "course registration")
    final = b.record(work/"gates"/root/"0054.json", last)
    spec = argparse.Namespace(lane=work.name, arm=root, registration=reg, code=COURSE,
                              index=54, parent=final["parent"], meta=final["meta"])
    entries, end = b.receipt_chain(work, d, spec)
    same({k:final[k] for k in end}, end, "course apex")
    anchor = None
    for j, (_, meta, report) in enumerate(entries, 1):
        p = work/"gates"/root/f"{j:04d}.json"
        g = b.record(p)
        same([g["prior_gate"], g["meta"], g["model"], g["stage"], g["reviewer_sha"],
              g["stage_reviewer_sha"], g["learn"], g["measured"]["wins"]],
             [anchor, b.digest(pack(meta)), meta["parts"]["model"], cfg["plan"][j-1]["stage"],
              BLOCK, STAGE, LEARN, report["summary"]["success"]], "course receipt")
        anchor = b.digest(pack(g))
    need(anchor==last, "course gate")
    return cfg, entries, dict(arm=root, gate=last, index=54, registration=reg, meta=final["meta"],
                              model=final["model"], counts=final["counts"])


def tape(entries):
    for i, entry in enumerate(entries, 1):
        rows = b.read_waves(entry)
        need(len(rows)==8, "waves")
        for w, wave in enumerate(rows):
            need(len(wave["groups"])==32, "groups")
            for j, group in enumerate(wave["groups"]):
                need(len(group["rides"])==8, "width")
                yield (i,w,j), group, entry[1]["files"]["groups.z"]


class World:
    """Static movement graph. Services are passable. Goals vary with the audited example."""
    def __init__(self, row):
        self.board = b.Board(row)
        self.name = row["name"]
        self.fuel, self.health = row["fuel"], row["health"]
        grid = row["grid"]
        self.w, self.h = len(grid[0]), len(grid)
        self.cells = {(x,y):c for y, line in enumerate(grid) for x,c in enumerate(line) if c!="#"}
        self.start, = [p for p,v in self.cells.items() if v=="A"]
        self.goal, = [p for p,v in self.cells.items() if v=="B"]
        self.cells[self.start] = self.cells[self.goal] = "."
        self.links = {}
        for x,y in self.cells:
            self.links[x,y] = {str(j):(x+u,y+v) for j,(u,v) in enumerate(STEPS)
                               if (x+u,y+v) in self.cells and
                               (x+u,y) in self.cells and (x,y+v) in self.cells}
        sites = [(x,y,1 if v=="F" else 2) for (x,y),v in self.cells.items() if v in "FR"]
        need(len(sites)<=18, "stations")
        self.posts = b"".join(struct.pack("<hhh",*site) for site in sites).ljust(108, b"\0")
        mem = bytearray([1])*(self.w*self.h)
        for x,y,k in sites:
            mem[y*self.w+x] = k+5
        self.memory = bytes(mem)
        self.fields = [self.distance([(x,y) for x,y,k in sites if k==v]) for v in (1,2)]
        self.direct = self.distance([self.start])

    def distance(self, origin):
        out = dict.fromkeys(origin, 0)
        q = deque(origin)
        while q:
            p = q.popleft()
            for v in self.links[p].values():
                if v not in out:
                    q.append(v)
                    out[v] = out[p]+1
        return out

    def minimum(self, goal):
        return self.board.shortest(self.start,goal,self.fuel,self.health,self.direct[goal])

    def task(self, goal):
        return dict(a=self.start, b=goal, source=self.name, fuel=self.fuel, health=self.health,
                    mode="native" if goal==self.goal else "reached", station=None,
                    direct=self.direct[goal], length=self.minimum(goal))


def observe_steps(world, words):
    """First free arrival under the original goal. A bump consumes an attempt."""
    pos, points, actions = world.start, [world.start], []
    seen = {pos}
    last_site = corner = None
    for attempt, act in enumerate(words[:128]):
        dest = world.links[pos].get(act)
        if dest is None:
            continue
        if actions and len(world.links[pos])==2 and act!=actions[-1][1] and dest!=points[-2]:
            corner = len(actions)
        actions.append((attempt,act))
        points.append(dest)
        pos = dest
        if pos==world.goal:
            break
        if world.cells[pos] in "FR":
            last_site = len(actions)
        elif pos not in seen:
            flags = []
            for is_site,pivot in [(True,last_site),(False,corner)]:
                if pivot is None:
                    continue
                gap = len(actions)-pivot
                band = "near" if gap<=3 else ("far" if 6<=gap<=24 else "other")
                if is_site:
                    mode = ("return" if points[pivot-1]==points[pivot+1] else
                            "straight" if actions[pivot-1][1]==actions[pivot][1] else "turn")
                    label, start = world.cells[points[pivot]], actions[pivot-1][0]
                else:
                    mode, label, start = "turn", "turn", actions[pivot][0]
                flags.append(dict(event=label, mode=mode, pivot=start, after=actions[pivot][0],
                                  distance=gap, band=band))
            radius = max(abs(a-c) for a,c in zip(world.start, pos))
            yield dict(b=pos, n=attempt+1, nmove=len(actions), radius=radius, flags=flags)
        seen.add(pos)


def pick(targets):
    pool = sorted(targets.values(), key=lambda p:(-p["radius"],p["n"],*p["b"][::-1],p["loc"]))
    candidates = {}
    for item in pool:
        for f in item["flags"]:
            if f["band"]=="other":
                continue
            if f["mode"]=="return":
                candidates.setdefault("service-return", []).append((item,f))
            candidates.setdefault(f["event"]+"-"+f["band"], []).append((item,f))
    used, covered, selected = set(), set(), []
    for bucket in ("service-return","F-near","F-far","R-near","R-far","turn-near","turn-far"):
        if bucket in covered or len(used)==6:
            continue
        for item, flag in candidates.get(bucket,()):
            if item["b"] not in used:
                selected.append(dict(item,bucket=bucket,focus=flag))
                used.add(item["b"])
                covered.add(flag["event"]+"-"+flag["band"])
                break
    rest = [item for item in pool if item["b"] not in used]
    for i, item in enumerate(rest[:6-len(used)]):
        selected.append(dict(item,bucket="other" if i else "farthest",focus={}))
    return selected


def audit_goal(world, candidate, supplied):
    ref = candidate.pop("ride")
    t, goal = candidate["n"], candidate["b"]
    words = ref["commands"][:t]
    events = [e for e in ref["services"] if e[0]<=t]
    candidate.update(commands=words, events=events)
    same(supplied["witness"], candidate, "D witness")
    task = world.task(goal)
    same(task, supplied["task"], "D relabel")
    focus = candidate["focus"]
    zone = []
    if focus:
        zone = [j for j in range(t) if -2<=j-focus["pivot"]<=3 or j==focus["after"]]
    obs, mem = hashlib.sha256(), bytearray(world.memory)
    visible = False
    pos = world.start
    visited = {pos}
    dx,dy,moved = 0,0,-1
    services = []
    repeats = bumps = 0
    for j,c in enumerate(words):
        x,y = pos
        codes = bytearray()
        for v in range(y-1,y+2):
            for u in range(x-1,x+2):
                k = 5 if (u,v)==goal else {"#":2,".":3,"F":6,"R":7}[world.cells.get((u,v),"#")]
                codes.append(k)
                if 0<=u<world.w and 0<=v<world.h:
                    mem[world.w*v+u] = k
        if focus and j==focus["after"]:
            visible = 5 in codes
        fd,rd = [field.get(pos, -1) for field in world.fields]
        obs.update(struct.pack("<11hB", x,y,goal[0]-x,goal[1]-y,world.w,world.h,dx,dy,moved,fd,rd,int(c)))
        obs.update(mem)
        obs.update(codes)
        obs.update(world.posts)
        dx,dy = STEPS[int(c)]
        target = world.links[pos].get(c)
        moved = int(target is not None)
        if moved:
            pos = target
            repeats += pos in visited
            visited.add(pos)
            token = world.cells[pos]
            if token in "FR":
                services.append([j+1,token])
        else:
            bumps += 1
        need((pos==goal)==(j+1==t), "D first arrival")
    same(services, events, "D route events")
    actual = supplied["ride"]
    world.board.physical(task, actual)
    expected = dict(commands=words, status="SUCCESS", success=True, steps=t, services=services,
                    bumps=bumps, repeats=repeats, diagonal=sum(c>="4" for c in words),
                    refuels=sum(a=="F" for _,a in services), repairs=sum(a=="R" for _,a in services),
                    actual_return=actual["actual_return"])
    same(supplied, dict(name=world.name,witness=candidate,task=task,ride=expected,obs=obs.hexdigest(),
                        zone=zone,in_window=visible), "D proof")
    return bool(zone)


def decision_record(receipt, lane, parent):
    need(parent["arm"] in ORIGINS and parent["index"] == 54, "course identity")
    same(receipt, dict(lane=lane, arm="choice-a", index=1, code=COURSE, verdict="pass",
                       reviewer_sha=CHOICE, parent=parent), "selected parent")


def decision(work, args, parent):
    need(args.judge == CHOICE, "selection checker pin")
    b.raw(CONTROL/"review_choice.py", CHOICE)
    receipt = b.record(work/"gates"/"choice-a"/"0001.json", args.decision)
    decision_record(receipt, work.name, parent)


def support_check(data):
    need(not data["pairs"] and not data["rejects"], "fork data outside D")
    plain = Counter(entry["name"] for entry in data["plain"])
    extra = Counter(entry["name"] for entry in data["extra"])
    need(min(len(plain),len(extra)) >= 32, "insufficient card support")
    need(max(plain.values()) == 1 and max(extra.values()) <= 6, "card multiplicities")


def origins(counts, name, winners, item):
    counts["target_outside_c"] += int(name not in winners)
    counts["from_loss"] += int(not item["ride"]["success"])


def audit_bank(work, entries, data):
    maps = b.record(work/"data/learn/rows.json", LEARN)
    rows = {r["name"]:r for r in maps}
    need(len(rows) == len(maps) == 900, "learn size")

    @lru_cache(maxsize=32)
    def world(name):
        return World(rows[name])

    @lru_cache(maxsize=900)
    def native(name):
        w = world(name)
        return w.task(w.goal)

    counts = Counter()
    presented, winners, best = set(), {}, defaultdict(dict)
    for loc, g, stamp in tape(entries):
        counts.update(groups=1,rides=8)
        t = g["task"]
        name = t["source"]
        need(name in rows, "not a learn source")
        if t["mode"] != "native":
            continue
        same(t,native(name),"native task")
        src = world(name)
        if g["issued"]["request"] == "original":
            presented.add(name)
        for k,r in enumerate(g["rides"]):
            pos = (*loc,k)
            counts.update(native=1, native_wins=int(r["success"]), native_steps=r["steps"])
            src.board.physical(t,r)
            if r["success"]:
                key = r["steps"],pos
                if name not in winners or key<winners[name][0]:
                    winners[name] = (key,dict(name=name,task=t,ride=r,loc=pos,tape=stamp))
            for row in observe_steps(src,r["commands"]):
                counts["prefixes"] += 1
                goal = row["b"]
                old = best[name].get(goal)
                if old is None or (row["n"],pos) < (old["n"],old["loc"]):
                    best[name][goal] = dict(row,loc=pos,stamp=stamp,ride=r)
    need(presented == set(rows) and counts["rides"] == 110592 and counts["groups"] == 13824,
         "incomplete course")
    same(data["plain"],[winners[name][1] for name in sorted(winners)],"plain winners")
    i = 0
    for name in sorted(rows):
        counts["distinct_targets"] += len(best[name])
        for item in pick(best[name]):
            origins(counts, name, winners, item)
            zone = audit_goal(world(name),item,data["extra"][i])
            counts["target_"+item["bucket"]] += 1
            counts["zone"] += int(zone)
            i += 1
    need(len(data["extra"])==i, "D size")
    counts.update(plain=len(winners),extra=i,pairs=0,forks=0,supported=0)
    return dict(counts)


def read_bank(work, args, parent, cfg):
    name = "bank-"+args.origin
    folder = b.path(work/"runs"/name)
    need({p.name for p in folder.iterdir()}==
         {"registration.json","evidence.json","plain.z","extra.z","pairs.z","rejects.z"}, "bank files")
    reg = b.record(folder/"registration.json",args.bank_reg)
    same(reg,dict(arm=args.origin,code=PRACTICE,parent=parent,learn=LEARN,
                  source_arch=cfg["architecture"],forks=False,decision=args.decision,judge=args.judge),"bank spec")
    proof = b.record(folder/"evidence.json",args.evidence)
    data = {}
    files = {}
    for key in ("plain","extra","pairs","rejects"):
        z = b.raw(folder/(key+".z"), proof["files"][key]["z"])
        decoder = zlib.decompressobj()
        doc = decoder.decompress(z,256*2**20)
        need(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "bank compression")
        data[key] = json.loads(doc)
        need(isinstance(data[key],list) and pack(data[key])==doc, "bank serialization")
        files[key] = dict(length=len(data[key]),raw=b.digest(doc),z=b.digest(z))
    same(proof,dict(files=files,source=args.bank_reg,counts=proof["counts"]), "evidence")
    approval = dict(lane=work.name,code=PRACTICE,arm=name,registration=args.bank_reg,parent=parent,
                    decision=args.decision, judge=args.judge,
                    evidence=args.evidence,reviewer_sha=args.checker,verdict="pass",index=1,
                    counts=proof["counts"],learn=LEARN)
    support_check(data)
    return approval, data


class Deals:
    """Independent D-exits sampler. All 128 baseline draws precede substitution."""
    def __init__(self, data, arm):
        need(arm == "d-exits", "D only")
        self.data = data
        self.goals = {}
        for j,row in enumerate(data["extra"]):
            self.goals.setdefault(row["name"], []).append(j)
        self.n = {"base":len(data["plain"]), "goal":len(self.goals)}
        need(self.n["base"]>1 and self.n["goal"]>0 and
             all(1<=len(v)<=6 for v in self.goals.values()), "goal multiplicity")
        self.names = sorted(self.goals)
        self.left = {k:deque() for k in self.n}
        self.randoms = {}
        self.stats = Counter()

    def rng(self,deck,kind):
        if (deck,kind) not in self.randoms:
            self.randoms[deck,kind] = random.Random(b.seed("practice",deck+"-"+kind))
        return self.randoms[deck,kind]

    def card(self,deck):
        q = self.left[deck]
        if not q:
            order = list(range(self.n[deck]))
            self.rng(deck,"cards").shuffle(order)
            q.extendleft(order)
        return q.popleft()

    def state(self):
        return {k:dict(n=n,left=list(reversed(self.left[k])),
                       rng={tag:g.getstate() for (deck,tag),g in self.randoms.items() if deck==k})
                for k,n in self.n.items()}

    def draw(self):
        plain = []
        for _ in range(128):
            i = self.card("base")
            t = self.rng("base","times").randrange(self.data["plain"][i]["ride"]["steps"])
            plain.append(["plain",i,t])
        result = plain[:64]
        marks = set(self.rng("goal","mark").sample(range(64),32))
        self.stats["marked"] += 32
        for j in range(64):
            name = self.names[self.card("goal")]
            i = self.rng("goal","goal").choice(self.goals[name])
            witness = self.data["extra"][i]
            ordinary = self.rng("goal","time").randrange(witness["ride"]["steps"])
            choices = witness["zone"]
            alt = self.rng("goal","other").choice(choices) if choices else ordinary
            use = bool(choices) and j in marks
            self.stats["usable"] += int(use)
            self.stats["different"] += int(use and ordinary!=alt)
            result.append(["extra",i,alt if use else ordinary])
        self.stats.update(row[0] for row in result)
        return result, b.digest(pack(plain))


def audit_deals(data, arm, saved):
    need(len(saved)==512, "draw count")
    stream = Deals(data,arm)
    keys = set()
    examples = Counter()
    norms, losses = [],[]
    first = stream.state()
    for j,item in enumerate(saved):
        expected, sha = stream.draw()
        same((item["draw"],item["common"]), (expected,sha), "draw "+str(j))
        for kind,index,_ in expected:
            keys.add((kind,index))
            examples[kind] += 1
        fields = {"draw","common","norm","loss"}
        if j in (0,511):
            fields.add("gradient")
            need(b.is_sha(item["gradient"]), "gradient digest")
        need(set(item)==fields, "update fields")
        for name, stats in [("loss",losses),("norm",norms)]:
            v = item[name]
            need(type(v) is float and math.isfinite(v) and v>=0, name)
            stats.append(v)
    need(sum(examples.values())==65536 and max(norms)>0, "inactive optimizer")
    report = dict(index=1, counts=dict(updates=512,examples=65536),examples=dict(examples),
                  stats=dict(stream.stats),fetched=len(keys),mean_loss=math.fsum(losses)/512,
                  positive=sum(v>0 for v in norms),max_norm=max(norms))
    return first, stream.state(), report


def audit_fit(work,args,parent,cfg,entries,approved,data):
    import torch

    torch.set_num_threads(1)
    need(not torch.cuda.is_initialized(), "CPU required")
    attest = b.record(work/"gates"/approved["arm"]/"0001.json", args.bank_gate)
    same(attest, approved, "bank authorization")
    run = work/"runs"/args.arm
    cfg_fit = b.record(run/"registration.json",args.fit_reg)
    expected = dict(arm=args.arm, code=PRACTICE, learn=LEARN, seed=96203, architecture=cfg["architecture"],
                    parent=parent, bank_registration=args.bank_reg, evidence=args.evidence,
                    decision=args.decision, judge=args.judge,
                    approved=args.bank_gate, initial=cfg_fit["initial"], cuda=cfg["cuda"], checker=args.checker,
                    steps=512, batch=128, lr=.0002, clip=1)
    same(cfg_fit, expected, "branch spec")
    jobs = list(b.path(run/"attempts").iterdir())
    need(len(jobs)==1 and re.fullmatch("[0-9a-f]{32}",jobs[0].name), "expected single submission")
    job = b.path(jobs[0])
    need({f.name for f in job.iterdir()}==b.FILES|{"COMMIT","meta.json"}, "attempt inventory")
    same(b.record(job/"COMMIT"),dict(index=1,meta=args.fit_meta),"fit committed")
    meta = b.record(job/"meta.json",args.fit_meta)
    counts = dict(updates=512,examples=65536)
    same(meta,dict(index=1,registration=args.fit_reg,parent=args.fit_reg,counts=counts,parts=meta["parts"],
                   files=meta["files"]), "fit link")
    need(set(meta["files"])==b.FILES and set(meta["parts"])==set(expected["initial"])==b.PARTS and
         all(map(b.is_sha,[*meta["parts"].values(),*meta["files"].values()])), "fit files")
    report = b.record(job/"report.json",meta["files"]["report.json"])
    current = (job,meta,report)
    updates = b.read_waves(current)
    initial,final,calculated = audit_deals(data,args.arm,updates)
    same(calculated,report,"fit statistics")
    original, st = b.load_state(entries[-1]),b.load_state(current)
    b.check_state(st, expected["initial"], {"rate":.0002}, True, torch, cfg["architecture"], 512)
    b.check_net(original["model"],cfg["architecture"])
    before, after = original["model"], st["model"]
    same(list(before), list(after), "model order")
    need(all(before[k].shape==after[k].shape for k in before), "model shape")
    blank = dict(state={},param_groups=st["adam"]["param_groups"])
    def actions(n):
        return dict(index=n,arm=args.arm,mode="offline")
    init = dict(model=parent["model"],adam=b.logical(blank),counts=b.logical(dict(updates=0,examples=0)),
                queue=b.logical({}),shuffle=b.logical(initial),actions=b.logical(actions(0)))
    init["global"] = cfg["initial"]["global"]
    same(init,cfg_fit["initial"],"root or optimizer initialization")
    same(st["queue"],report["stats"],"queue")
    same(st["actions"],actions(512),"action clock")
    need(b.logical(final)==meta["parts"]["shuffle"], "draw state")
    need(not torch.cuda.is_initialized(),"unexpected CUDA")
    return dict(lane=work.name,arm=args.arm,index=1,code=PRACTICE,registration=args.fit_reg,
                parent=args.fit_reg,meta=args.fit_meta,prior_gate=None,counts=counts,
                verdict="pass",reviewer_sha=args.checker,learn=LEARN,model=meta["parts"]["model"],
                source=parent,bank=args.bank_gate,report=report,files=meta["files"],
                decision=args.decision, judge=args.judge,
                common=b.digest(pack([row["common"] for row in updates])))


def synthetic():
    # Entirely in memory: a forced turn at F and the straight 6-step probe.
    def board(grid):
        return World(dict(name="synthetic",grid=grid,fuel=3,health=100))

    elbow = board(["A.F","##.","##B"])
    arrival = list(observe_steps(elbow,"112"))[-1]
    same([q["event"] for q in arrival["flags"]], ["F","turn"], "simultaneous events")
    need(arrival["flags"][0]["mode"]=="turn" and elbow.minimum(elbow.goal)==4, "elbow")
    world = board(["A..F..B"])
    witness = dict(commands="111111", services=[[3,"F"]])
    goals = {h["b"]:dict(h,loc=(1,0,0,0),stamp="s",ride=witness)
             for h in observe_steps(world,witness["commands"])}
    selected = pick(goals)
    same([e["n"] for e in selected],[5,4,2,1],"goal priorities")
    proof = dict(selected[0])
    del proof["ride"]
    proof.update(commands="11111",events=[[3,"F"]])
    ride = dict(commands="11111",steps=5,services=[[3,"F"]],status="SUCCESS",success=True,
                bumps=0,diagonal=0,repeats=0,refuels=1,repairs=0,actual_return=1.)
    obs = hashlib.sha256()
    for x,mem in enumerate(("..?F???","...F???","...F???","...F.??","...F.B?")):
        chars = "?#.ABFR"
        window = "###"+("#.." if x==0 else "...F.B."[x-1:x+2])+"###"
        obs.update(struct.pack("<11hB",x,0,5-x,0,7,1,int(x!=0),0,1 if x else -1,abs(x-3),-1,1))
        obs.update(bytes(chars.index(c)+1 for c in mem+window))
        obs.update(struct.pack("<hhh",3,0,1)+bytes(102))
    supplied = dict(name=world.name,witness=proof,task=world.task((5,0)),ride=ride,
                    obs=obs.hexdigest(),zone=list(range(5)),in_window=False)
    need(audit_goal(world,dict(selected[0]),supplied),"probe zone")
    try:
        audit_goal(world,dict(selected[0]),dict(supplied,obs="0"*64))
    except ValueError:
        pass
    else:
        raise ValueError("unverified observation")

    # A goal on an original loss is still admissible if actually reached in its prefix.
    line = board(["A..B"])
    lost = dict(commands="110",steps=3,services=[],status="EMPTY",success=False,
                bumps=1,diagonal=0,repeats=0,refuels=0,repairs=0,actual_return=0.)
    line.board.physical(line.task(line.goal), lost)
    lost_prefixes = {h["b"]:dict(h,loc=(1,0,0,0),stamp="s",ride=lost)
                     for h in observe_steps(line,lost["commands"])}
    first, second = pick(lost_prefixes)
    same([first["n"],second["n"]], [2,1], "prior loss prefixes")
    changed_goal = dict(first)
    del changed_goal["ride"]
    changed_goal.update(commands="11",events=[])
    achieved = dict(lost,commands="11",steps=2,status="SUCCESS",success=True,bumps=0,actual_return=1.)
    obs = hashlib.sha256()
    for x,mem in enumerate(("..??","..B?")):
        window = "###"+("#.." if x==0 else "..B")+"###"
        obs.update(struct.pack("<11hB",x,0,2-x,0,4,1,int(x!=0),0,1 if x else -1,-1,-1,1))
        obs.update(bytes("?#.ABFR".index(c)+1 for c in mem+window))
        obs.update(bytes(108))
    correct = dict(name=line.name,witness=changed_goal,task=line.task((2,0)),ride=achieved,
                   obs=obs.hexdigest(),zone=[],in_window=False)
    audit_goal(line,dict(first),correct)
    totals = Counter()
    origins(totals, "a", {"a"}, first)
    origins(totals, "b", {"a"}, second)
    same(totals, {"target_outside_c":1,"from_loss":2}, "loss versus uncovered card")

    rejected = 0

    def reject(function, *args):
        nonlocal rejected
        try:
            function(*args)
        except (ValueError, KeyError, TypeError, IndexError):
            rejected += 1
        else:
            raise RuntimeError("negative accepted")

    reject(audit_goal,line,dict(first),dict(correct,ride=lost))
    reject(audit_goal,line,dict(first),dict(correct,witness=dict(changed_goal,commands="10")))
    reject(audit_goal,line,dict(first),dict(correct,witness=dict(changed_goal,loc=(2,0,0,0))))
    reject(audit_goal,line,dict(first),dict(correct,task=line.task(line.goal)))
    for root in ORIGINS:
        parent = dict(arm=root,index=54,registration="a"*64,counts={},model="b"*64,
                      gate="c"*64,meta="d"*64)
        receipt = dict(lane="alpha",arm="choice-a",index=1,code=COURSE,reviewer_sha=CHOICE,
                       verdict="pass",parent=parent)
        decision_record(receipt,"alpha",parent)
        for key, value in [("lane","beta"), ("arm","d-exits"), ("index",0), ("code",PRACTICE),
                           ("reviewer_sha",STAGE), ("verdict","fail"), ("parent",dict(parent,index=53)),
                           ("parent",dict(parent,model="f"*64)), ("parent",dict(parent,gate="b"*64))]:
            reject(decision_record,dict(receipt,**{key:value}),"alpha",parent)

    cards = [dict(name=str(i)) for i in range(32)]
    test = dict(plain=cards, extra=cards*6, pairs=[], rejects=[])
    support_check(test)
    for k,v in [("plain",cards[:-1]),("extra",cards[:-1]*7),("plain",cards*2),("extra",cards*7),
                ("pairs",cards[:1]),("rejects",cards[:1])]:
        reject(support_check,dict(test,**{k:v}))

    wins = dict(ride,commands="111111",steps=6)
    toy = dict(plain=[dict(ride=wins)]*3,
               extra=[dict(name=world.name,ride=dict(steps=n),zone=list(range(n)) if n==5 else [])
                      for n in (5,4,2,1)])
    generator = Deals(toy,"d-exits")
    rows = []
    for j in range(512):
        draw,sha = generator.draw()
        row = dict(draw=draw,common=sha,loss=.8,norm=.1)
        if j in (0,511):
            row.update(gradient="a"*64)
        rows.append(row)
    _, final, report = audit_deals(toy,"d-exits",rows)
    same(final,generator.state(),"draw streams")
    same(report["stats"],dict(plain=32768,extra=32768,marked=16384,usable=4137,different=3326),
         "D reference")
    reject(audit_deals,toy,"d-exits",rows[:-1])
    reject(audit_deals,toy,"d-uniform",rows)
    rows[511]["draw"][-1][1] += 1
    reject(audit_deals,toy,"d-exits",rows)
    print("SYNTHETIC",pack(report["stats"]).decode(),"rejected",rejected)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode and __debug__, "use -I -B")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if sys.argv[1:]==["--synthetic"]:
        synthetic()
        return
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes = cli.add_subparsers(dest="mode",required=True)
    for mode in ["bank","fit"]:
        cmd = modes.add_parser(mode,allow_abbrev=False)
        cmd.add_argument("lane",choices=("alpha","beta"))
        cmd.add_argument("origin",choices=sorted(ORIGINS))
        for field in ["code","course_reg","course_gate","decision","judge","bank_reg","evidence","checker"]:
            cmd.add_argument(field)
        if mode=="fit":
            cmd.add_argument("bank_gate")
            cmd.add_argument("arm",choices=("d-exits",))
            cmd.add_argument("fit_reg")
            cmd.add_argument("fit_meta")
        cmd.add_argument("--publish",action="store_true")
    args = cli.parse_args()
    need(all(b.is_sha(v) for k,v in vars(args).items()
             if k not in {"mode","origin","lane","arm","publish"}), "SHA format")
    need(args.code==PRACTICE and b.digest(b.raw(Path(__file__).absolute()))==args.checker, "version")
    need(CONTROL.name=="control" and b.ROOT.name=="E-0116", "run original verifier")
    need(args.judge == CHOICE, "selection checker")
    b.raw(CONTROL/"review_stage.py", STAGE)
    work = b.path(b.ROOT/"exec"/args.lane)
    name = "bank-"+args.origin if args.mode=="bank" else args.arm
    dest = b.path(work/"gates"/name/"0001.json")
    if args.publish:
        need(not os.path.lexists(dest),"approval exists")
    pin(work,"r010",COURSE)
    pin(work,"r011",PRACTICE)
    cfg,entries,parent = course(work,args)
    decision(work,args,parent)
    approval,data = read_bank(work,args,parent,cfg)
    if args.mode=="bank":
        same(audit_bank(work,entries,data), approval["counts"],"collection counters")
        marker = approval
    else:
        marker = audit_fit(work,args,parent,cfg,entries,approval,data)
    decision(work,args,parent)
    b.raw(Path(__file__).absolute(), args.checker)
    b.raw(work/"runs"/("bank-"+args.origin)/"registration.json",args.bank_reg)
    b.raw(work/"runs"/("bank-"+args.origin)/"evidence.json",args.evidence)
    document = pack(marker)
    if args.publish:
        b.publish(dest,document)
    print("APPROVED" if args.publish else "VERIFIED",b.digest(document), document.decode(),flush=True)


if __name__=="__main__":
    main()
