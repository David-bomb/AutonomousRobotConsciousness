"""E-0116 independent CPU verifier of paired learning and monitor provenance.

The only publication is a single new gate in the named working lane. All public
observations, choices, budgets, proposals, labels and training draws are checked
from the preserved evidence. We never infer a policy or open evaluation data
outside the lane's own monitor. Inherited verifier: E-0115 review_pairs.py, SHA256
a5e0063bf04fec8b8c28ccf417159b5d4d0388c821fcbb6be7008c11d801555a.
"""
import argparse
from collections import Counter, defaultdict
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
import zlib

CONTROL = Path(__file__).absolute().parent
REVISION = "9678d533d68a4e69cbeef26543708b32e74406ef64b4a30cca27116281ec12ab"
CURRICULUM = "96687242832d2d599b1bfb6ef2edc6503c82982a228f46bb0f4d6b9582c68b2f"
KI = "5fe3c888f99df2f4c24f6200ecab9177d0bf34e92aafb74a72ae057400083b3f"
MOVES = ("NORTH","EAST","SOUTH","WEST","NE","SE","SW","NW")
SEED = 96203
CLOCK = dict(updates=512,examples=65536)
WINDOWS = (("sample14","equal54","a54","plain22","d-exits","i-ordered","k-pair"),
           ("old8","fresh8"),("control8","uniform8","margin8"),
           ("prior8","next8","repair8","mix8","slow8"))
ORDER = sum(WINDOWS,())
ARMS = ORDER[6:]
PHASE = {"k1":(0,"k"),"k2":(1,"k2"),"r2":(2,2),"k3":(3,"k3"),"r3":(3,3)}
SOURCES = ("k1","k1","k2","k2","uniform","margin","k2","k3","margin","mix","mix")
SLOTS = {arm:(source,8 if arm.endswith("8") else 32) for arm,source in zip(ARMS,SOURCES,strict=True)}


def external(name,pin):
    p = CONTROL/(name+".py")
    if p.resolve()!=p or p.stat().st_nlink!=1 or any(x.is_symlink() or x.is_junction() for x in (p,*p.parents)):
        raise ValueError("reviewer path")
    src = p.read_bytes()
    if hashlib.sha256(src).hexdigest()!=pin:
        raise ValueError("reviewer SHA "+name)
    mod = types.ModuleType(name)
    mod.__file__ = str(p)
    exec(compile(src,str(p),"exec"),mod.__dict__)
    return mod


cc = external("review_curriculum",KI)
pc,b = cc.pc,cc.b
ka = external("review_choice",pc.CHOICE)
need,same,sha,pack = b.require,b.same,cc.sha,b.pack


def subset(actual,expected,label):
    same({k:actual[k] for k in expected},expected,label)


def bound(work,args,arm):
    return dict(arm=arm,lane=work.name,index=1,code=REVISION,reviewer_sha=args.checker,verdict="pass")


def prior(work,args,arm,digest):
    need(b.is_sha(digest),"required authorization")
    doc = b.record(work/"gates"/arm/"0001.json",digest)
    subset(doc,bound(work,args,arm),"authorized "+arm)
    return doc


def decode(path,signature,raw_hash=None,*,inspect=True):
    need(b.is_sha(signature) and (raw_hash is None or b.is_sha(raw_hash)),"expected SHA")
    data = b.raw(path,signature)
    h = hashlib.sha256()
    unpack = zlib.decompressobj()
    raw = bytearray() if inspect else None
    for start in range(0,len(data),4096):
        part = unpack.decompress(data[start:start+4096])
        h.update(part)
        if inspect:
            raw.extend(part)
    need(unpack.eof and not unpack.unused_data and not unpack.unconsumed_tail,"compression")
    need(raw_hash is None or h.hexdigest()==raw_hash,"raw digest")
    if inspect:
        rows = json.loads(raw)
        need(pack(rows)==raw,"canonical tape")
        return rows


def stage(arm):
    need(arm in ARMS,"unregistered arm")
    return next(i for i,window in enumerate(WINDOWS) if arm in window)


def rate(arm):
    need(arm in ARMS,"student arm")
    return .00005 if arm=="slow8" else .0002


def architecture(cfg):
    value = cfg["architecture"]
    need(value in ("direction","d4") and cfg["parent"]["architecture"]==value and
         cfg["initial"]["model"]==cfg["parent"]["model"],"architecture or initial policy")
    return value


def check_course(cfg, parent, base, tip):
    arch = base["architecture"]
    need(arch in ("d4","direction") and parent["counts"]==CLOCK and
         cfg["initial"]["model"]==parent["model"],"initial curriculum")
    same(cfg,dict(arm="i-ordered",code=CURRICULUM,checker=KI,learn=pc.LEARN,seed=SEED,
                  architecture=arch,parent=parent,nomination="-",deck=cfg["deck"],seal=cfg["seal"],
                  initial=cfg["initial"],sizes=[577,577,577,900],cuda=base["cuda"],temperature=.8,
                  lr=.000025,width=8,mode="ordered",accumulate=True,epochs=2),"curriculum specification")
    same((tip["groups"],tip["rides"],tip["waves"]),(2631,21048,86),"curriculum volume")
    need(b.integer(tip["updates"],0) and tip["updates"]<=172 and tip["updates"]%2==0,
         "accumulation budget")
    return arch


def curriculum(work,reg,gate):
    cfg,entries = cc.chain(work,"i-ordered",KI,reg,4,gate)
    d = cfg["parent"]
    parent,base,_ = cc.root_binding(work,"d-exits",d["registration"],d["gate"])
    arch = check_course(cfg,parent,base,entries[-1][1]["counts"])
    need(all(b.is_sha(cfg[k]) for k in ("deck","seal")),"deck pins")
    rows,_,receipt = cc.deck_files(work,"i",cfg["deck"],KI)
    same(b.record(work/"gates/deck-i/0001.json",cfg["seal"]),receipt,"authorized deck")
    previous = None
    for j,item in enumerate(entries,1):
        _,hdr,report = item
        expected = dict(cc.marker(work,"i-ordered",KI,reg,previous,item,CURRICULUM),
                        learn=pc.LEARN,stage=j,source=parent,decision=base["decision"],
                        judge=pc.CHOICE,architecture=arch,deck_gate=cfg["seal"],signals=report["signals"],
                        nonzero=report["gradients"],wins=report["summary"]["success"])
        g = b.record(work/"gates"/"i-ordered"/f"{j:04d}.json")
        same(g,expected,"curriculum gate")
        previous = sha(g)
    need(previous==gate,"curriculum tip")
    return dict(arm="i-ordered",code=CURRICULUM,checker=KI,architecture=arch,gate=gate,index=4,
                registration=reg,meta=sha(hdr),model=g["model"],counts=hdr["counts"]),cfg,item


def student(work,args,arm,reg,meta):
    need(arm in ARMS,"student")
    folder = work/"runs"/arm
    cfg = b.record(folder/"registration.json",reg)
    subset(cfg,dict(arm=arm,code=REVISION,checker=args.checker,learn=pc.LEARN,seed=96203,
                    steps=512,batch=128,architecture=architecture(cfg),clip=1,lr=rate(arm)),
           "submission header")
    only, = list(b.path(folder/"attempts").iterdir())
    entry = cc.read_item(only)
    _,hdr,_ = entry
    same(hdr,dict(index=1,registration=reg,parent=reg,counts=CLOCK,parts=hdr["parts"],files=hdr["files"]),
         "single sealed submission")
    need(sha(hdr)==meta,"external student tip")
    return cfg,entry


def snapshot(work,args,arm,reg,gate):
    need(b.is_sha(reg) and b.is_sha(gate),"terminal roots")
    if arm=="i-ordered":
        return curriculum(work,reg,gate)
    need(arm in ARMS,"paired origin")
    mark = prior(work,args,arm,gate)
    cfg,item = student(work,args,arm,reg,mark["meta"])
    subset(mark,cc.marker(work,arm,args.checker,reg,None,item,REVISION),"frozen generation")
    same((mark["source"],mark["report"],mark["files"],mark["release"],mark["selection"]),
         (cfg["parent"],item[2],item[1]["files"],cfg["release"],cfg["permit"]),"fit binding")
    need(cfg["composition"]==arm,"composition")
    return dict(arm=arm,code=REVISION,checker=args.checker,architecture=architecture(cfg),gate=gate,index=1,
                registration=reg,meta=mark["meta"],model=mark["model"],counts=CLOCK),cfg,item


def monitor(work,args,arm,digest):
    """The pinned monitor verifier reconstructs observations and checks the greedy trace."""
    need(arm in ORDER[5:],"parent eligibility")
    folder = b.path(work/"measures"/arm/"native")
    need({p.name for p in folder.iterdir()}=={"lock.json","result.json","rides.z"},"measurement files")
    result = b.record(folder/"result.json",digest)
    lock = b.record(folder/"lock.json",result["token"])
    src = lock["proof"]
    proof,cfg,item = snapshot(work,args,arm,src["registration"],src["gate"])
    ordinal = ORDER.index(arm)+1
    maps = b.record(work/"data/monitor/rows.json",ka.M)
    b.raw(work/"skills/panel02.json",ka.H)
    library = b.Library(maps)
    need(len(library.names)==len(maps)==100,"monitor coverage")
    tasks = [library.board(name).native() for name in sorted(library.names)]
    same(lock,dict(proof=proof,monitor=ka.M,panel="native",exercises=ka.H,
                   ordinal=ordinal,tasks=sha(tasks),batch=32,pad="first"),"monitor lock")
    rows = decode(folder/"rides.z",result["tape"])
    stats = ka.verify_rows(rows,tasks,library)
    for c,n in (("optional",18),("on_path",74),("detour",8)):
        need(stats["classes"][c][1]==n,"class size")
    same(result,dict(arm=arm,panel="native",ordinal=ordinal,counts=proof["counts"],token=sha(lock),
                     model=proof["model"],tape=result["tape"],metrics=stats),"monitor report")
    return proof,ka.rank(stats,ordinal),sha(result)


def check_selector(work,pin,review):
    need(b.is_sha(pin) and b.is_sha(review),"selection versions")
    frozen = CONTROL/"frozen/r014"
    catalog = json.loads(b.raw(frozen/"pin.json",pin))["files"]
    need({p.relative_to(frozen).as_posix() for p in frozen.rglob("*") if b.path(p).is_file()}==
         set(catalog)|{"pin.json"},"selection inventory")
    for filename,digest in catalog.items():
        p = frozen/filename
        need(p.resolve().is_relative_to(frozen) and b.is_sha(digest),"frozen path")
        b.raw(p,digest)
    pc.pin(work,"r014",pin)
    return external("review_select",review)


def start(work,args):
    k = args.window
    out = bound(work,args,"start-"+str(k))
    if k<2:
        arm = ("i-ordered","k-pair")[k]
        proof,rank,digest = monitor(work,args,arm,None)
        same((proof["registration"],proof["gate"]),(args.registration,args.gate),"fixed course")
        return dict(**out,window=k,parent=proof,result=digest)
    # verify_parent is defined in independently pinned review_select.py. It rechecks
    # the complete preceding decision, the signed skips and the threshold for W3.
    verifier = check_selector(work,args.pin14,args.checker14)
    info = verifier.verify_parent(work,k-1,args.slate,args.permit,args.pin14,args.checker14,REVISION,args.checker)
    results = info["results"]
    names = [name for name,digest in results]
    validate_inventory(k,names)
    need(all(b.is_sha(h) for arm,h in results) and len({h for arm,h in results})==len(names),
         "monitor inventory")
    audited = [monitor(work,args,arm,h) for arm,h in results]
    need(len({p["model"] for p,r,h in audited})==len(audited),"duplicate policy")
    proof,rank,digest = min(audited,key=lambda p:p[1])
    same((proof,rank[-1]),(info["parent"],info["ordinal"]),"strict global ranking")
    reuse = False
    if k==3:
        permit_w3(proof,rank,audited[0][1])
        earlier = prior(work,args,"start-2",info["prior"])
        reuse = pack(proof)==pack(earlier["parent"])
        need(reuse==(proof["model"]==earlier["parent"]["model"]),"ambiguous reuse")
    else:
        need(info["prior"]=="-","unexpected prior decision")
    return dict(**out,window=k,parent=proof,result=digest,slate=args.slate,decision=args.permit,
                pin14=args.pin14,checker14=args.checker14,prior=info["prior"],reuse=reuse)


def release(work,args,k,permit):
    out = prior(work,args,"start-"+str(k),permit)
    parent = out["parent"]
    expected = (("i-ordered",),("k-pair",),("k-pair",*WINDOWS[1]),WINDOWS[1]+WINDOWS[2])[k]
    need(out["window"]==k and parent["arm"] in expected,"start parent")
    proof,root,item = snapshot(work,args,parent["arm"],parent["registration"],parent["gate"])
    same(parent,proof,"parent generation")
    if k==3:
        earlier = prior(work,args,"start-2",out["prior"])
        same(out["reuse"],pack(proof)==pack(earlier["parent"]),"interventions cannot be repeated")
    return out,root,item


def worlds(work):
    maps = b.record(work/"data/learn/rows.json",pc.LEARN)
    rows = {row["name"]:row for row in maps}
    need(len(rows)==len(maps)==900,"learn coverage")
    @lru_cache(maxsize=32)
    def world(name):
        return pc.World(rows[name])
    return sorted(rows),world


def frames(w,t,ride,visible=None):
    """Reconstruct public views, movement and termination without the project simulator."""
    b.ride_check(t,ride)
    pos,goal = tuple(t["a"]),tuple(t["b"])
    fuel,health = t["fuel"],t["health"]
    memory = [["?"]*w.w for _ in range(w.h)]
    for (x,y),symbol in w.cells.items():
        if symbol in "FR":
            memory[y][x] = symbol
    seen = {pos}
    last = moved = terminal = None
    visits = []
    bumps = loops = 0
    for clock,c in enumerate(ride["commands"],1):
        need(terminal is None,"past terminal")
        x,y = pos
        window = []
        for yy in range(y-1,y+2):
            near = []
            for xx in range(x-1,x+2):
                symbol = "B" if (xx,yy)==goal else w.cells.get((xx,yy),"#")
                near.append(symbol)
                if 0<=xx<w.w and 0<=yy<w.h:
                    memory[yy][xx] = symbol
            window.append("".join(near))
        if visible is not None:
            for k in "FR":
                if not visible[k] and any(k in line for line in window):
                    visible[k] = clock
        fd,rd = (dist.get(pos) for dist in w.fields)
        public = sha([["".join(line) for line in memory],window,pos,goal[0]-x,goal[1]-y,fd,rd,last,moved])
        tail = w.cells[pos]
        last = MOVES[int(c)]
        target = w.links[pos].get(c)
        moved = target is not None
        fuel -= 1
        health -= int(clock%2==0)
        if moved:
            pos = target
            loops += pos in seen
            seen.add(pos)
            token = w.cells[pos]
            if token in "FR":
                visits.append((clock,token))
                if token=="F":
                    fuel=100
                else:
                    health=100
        else:
            bumps += 1
        if pos==goal:
            terminal = "SUCCESS"
        elif fuel==0:
            terminal = "EMPTY"
        elif health==0:
            terminal = "BROKEN"
        elif clock==8*w.w*w.h:
            terminal = "LIMIT"
        yield public,int(c),moved,tail
    same([terminal,bumps,loops,visits],[ride["status"],ride["bumps"],ride["repeats"],ride["services"]],
         "independent replay")


class Scores:
    """One table per inference cache. Unused rows, fallback keys and ambiguous encodings fail."""
    def __init__(self,rows):
        import numpy as np
        self.table = {}
        self.used = set()
        for key,data in rows:
            need(b.is_sha(key) and b.is_sha(data) and key not in self.table,"invalid score key")
            z = np.frombuffer(bytes.fromhex(data),dtype="<f4")
            need(z.shape==(8,) and np.isfinite(z).all(),"non-finite score")
            self.table[key] = z

    def query(self,key):
        need(key in self.table,"missing score")
        self.used.add(key)
        return self.table[key]

    def finish(self):
        need(self.used==self.table.keys(),"unused score")


def actions(w,group,table,j,variants,phase):
    import numpy as np
    item = group["rides"][j]
    gen = np.random.Generator(np.random.PCG64(b.seed(phase,"action",f'{group["uid"]}.{j}')))
    greedy = []
    last = None
    for pos,(key,command,_,_) in enumerate(frames(w,group["task"],item["ride"])):
        z = table.query(key)
        best = int(np.argmax(z))
        q = z / np.float32(.8)
        need(q.dtype==np.float32 and np.isfinite(q).all(),"temperature")
        noise = gen.gumbel(size=8)
        actual = int(np.argmax(q+noise))
        for other in variants.get(key,()):
            need(int(np.argmax(other/np.float32(.8)+noise))==actual,"cache changes noisy action")
        need(command==actual,"sampled command")
        greedy.append(str(best))
        if best!=actual:
            last = pos
    same(item,dict(ride=item["ride"],greedy="".join(greedy),last=last,noise=sha(gen.bit_generator.state)),
         "greedy tape, divergence or stream")


def contrast(w,group,member,table):
    rec = group["rides"][member]
    pair = group["pair"]
    pivot = rec["last"]
    win = rec["ride"]
    other = pair["alternative"]
    first = win["commands"][:pivot]
    good,bad = int(win["commands"][pivot]),int(rec["greedy"][pivot])
    need(good!=bad and other["commands"].startswith(first+str(bad)),"alternative prefix")
    for ride,cmd in ((win,good),(other,bad)):
        for j,(key,c,_,_) in enumerate(frames(w,group["task"],ride)):
            if j<pivot:
                continue
            z = table.query(key)
            if j==pivot:
                need(key==pair["view"] and z.tobytes().hex()==pair["scores"] and
                     int(z.argmax())==bad and c==cmd,"pivot command")
            else:
                need(c==int(z.argmax()),"suffix is not greedy")
    same(pair,dict(member=member,step=pivot,positive=good,negative=bad,view=pair["view"],
                   scores=pair["scores"],success=win,alternative=other),"contrast witness")
    table.finish()


def outcomes(groups):
    labels = defaultdict(set)
    for g in groups:
        if "pair" in g:
            p = g["pair"]
            if not p["alternative"]["success"]:
                labels[p["view"]].add(p["positive"])
    for g in groups:
        if "pair" not in g:
            outcome = "no win" if g["plain"] is None else "no alternative"
        elif g["pair"]["alternative"]["success"]:
            outcome = "both won"
        else:
            p = g["pair"]
            outcome = "accepted" if labels[p["view"]]=={p["positive"]} and p["negative"]!=p["positive"] else "conflict"
        need(g["reason"]==outcome,"contradiction resolution")


def check_table(log):
    import numpy as np
    primary,changes = {},defaultdict(set)
    count = 0
    for chunk in (*log["samples"],*log["pairs"]):
        for k,hexscore in chunk:
            count += 1
            first = primary.setdefault(k,hexscore)
            if first!=hexscore:
                changes[k].update((first,hexscore))
    same(log["differences"],sorted(changes),"uncounted cache variations")
    variants = {}
    for key,series in changes.items():
        vals = [np.frombuffer(bytes.fromhex(z),dtype="<f4") for z in sorted(series)]
        need(all(x.shape==(8,) and np.isfinite(x).all() for x in vals)
             and len({int(v.argmax()) for v in vals})==1,"cache changes greedy action")
        variants[key] = vals
    return variants,Counter(unique_views=len(primary),cache_rows=count,different_scores=len(variants))


def check_samples(names,world,groups,log,phase="k"):
    need(set(log)=={"samples","pairs","differences"} and len(groups)==len(names)
         and len(log["samples"])==(len(groups)+15)//16,"K coverage")
    variants,counts = check_table(log)
    splits = 0
    for chunk,raw in enumerate(log["samples"]):
        table = Scores(raw)
        for uid in range(chunk*16,min((chunk+1)*16,len(groups))):
            g = groups[uid]
            w = world(names[uid])
            same((g["uid"],g["task"]),(uid,w.task(w.goal)),"sampled task")
            need(len(g["rides"])==8,"sampling width")
            wins = []
            for j,v in enumerate(g["rides"]):
                actions(w,g,table,j,variants,phase)
                ride = v["ride"]
                counts.update(episodes=1,steps=ride["steps"],wins=int(ride["success"]))
                if ride["success"]:
                    wins.append((ride["steps"],j))
            winners = [j for _,j in sorted(wins)]
            plain = winners[0] if winners else None
            selected = next((j for j in winners if g["rides"][j]["last"] is not None),None)
            same([g["plain"],g["pick"]],[plain,selected],"K winner")
            expected = {"uid","task","rides","plain","pick","reason"}
            if selected is not None:
                expected.add("pair")
                contrast(w,g,selected,Scores(log["pairs"][splits]))
                splits += 1
                counts.update(comparisons=2,paired_steps=sum(g["pair"][name]["steps"]
                                                            for name in ("success","alternative")))
            need(set(g)==expected,"pair coverage")
        table.finish()
    need(splits==len(log["pairs"]),"paired score coverage")
    outcomes(groups)
    counts.update(g["reason"] for g in groups)
    return dict(counts)


def choices(uid,steps,methods):
    count = min(8,len(steps))
    order = sorted(steps,key=lambda i:(steps[i]["gap"],i))
    chosen = {"margin":sorted(order[:count])}
    if "uniform" in methods:
        gen = random.Random(b.seed("repair","uniform",uid))
        chosen["uniform"] = sorted(gen.sample(sorted(steps),count))
    return chosen


def proposal(w,uid,g,table,methods):
    t = w.task(w.goal)
    seen,first = set(),{}
    for i,(key,a,_,_) in enumerate(frames(w,t,g["base"])):
        z = table.query(key)
        top,other = sorted(range(8),key=lambda j:(-float(z[j]),j))[:2]
        need(a==top,"baseline greedy")
        if key in seen:
            continue
        seen.add(key)
        first[i] = dict(step=i,view=key,scores=z.tobytes().hex(),negative=top,positive=other,
                        gap=float(z[top])-float(z[other]))
    selected = choices(uid,{} if g["base"]["success"] else first,methods)
    union = sorted(set().union(*selected.values()))
    return dict(uid=uid,task=t,base=g["base"],distinct=len(seen),selected=selected,
                candidates=[first[j] for j in union])


def probe(w,plan,point,ride,table):
    pivot = point["step"]
    before = plan["base"]["commands"]
    need(not plan["base"]["success"] and pivot<len(ride["commands"]) and
         ride["commands"][:pivot]==before[:pivot] and before[pivot]==str(point["negative"]),
         "intervention prefix")
    for j,(key,a,_,_) in enumerate(frames(w,plan["task"],ride)):
        z = table.query(key)
        if j==pivot:
            same((key,a,z.tobytes().hex()),(point["view"],point["positive"],point["scores"]),
                 "single second choice")
        else:
            need(a==int(z.argmax()),"intervention outside pivot")


def resolve_repair(groups,methods):
    stats = Counter()
    owners = defaultdict(set)
    choices_by_row = []
    for row in groups:
        base,candidates = row["base"],row["candidates"]
        stats.update(baselines=1,steps=base["steps"],wins=int(base["success"]),
                     unique_probes=len(candidates),positions=sum(map(len,row["selected"].values())),
                     probe_steps=sum(v["ride"]["steps"] for v in candidates),
                     victories=sum(v["ride"]["success"] for v in candidates))
        picked = {}
        for rule in methods:
            valid = [(p["step"],j) for j,p in enumerate(candidates)
                     if p["step"] in row["selected"][rule] and p["ride"]["success"]]
            if valid:
                _,idx = min(valid)
                p = candidates[idx]
                picked[rule] = idx
                owners[rule,p["view"]].add(p["positive"])
        choices_by_row.append(picked)
    for row,picked in zip(groups,choices_by_row,strict=True):
        expected = {}
        for rule in methods:
            if rule not in picked:
                result = "plain" if row["base"]["success"] else "failed"
            else:
                p = row["candidates"][picked[rule]]
                safe = owners[rule,p["view"]]=={p["positive"]} and p["positive"]!=p["negative"]
                result = "accepted" if safe else "conflict"
            expected[rule] = result
            stats[rule+"_"+result] += 1
        same((row["pair"],row["reason"]),(picked,expected),"earliest probe and incompatibilities")
    need(stats["unique_probes"]<=stats["positions"]<=
         8*len(methods)*(len(groups)-stats["wins"]),"probe budget")
    return dict(stats)


def check_repair(names,world,groups,logs,plan,registration,methods):
    need(len(names)==len(groups) and len(logs)==(len(names)+15)//16,"repair coverage")
    expected = []
    for j,block in enumerate(logs):
        need(set(block)=={"base","extra"},"score table partition")
        base = Scores(block["base"])
        for uid in range(j*16,min(len(groups),j*16+16)):
            expected.append(proposal(world(names[uid]),uid,groups[uid],base,methods))
        base.finish()
    base_sha = sha([{"base":log["base"]} for log in logs])
    same(plan,dict(source=registration,score_hash=base_sha,rows=expected),"committed interventions")
    for j,block in enumerate(logs):
        table = Scores(block["base"]+block["extra"])
        table.used.update(key for key,z in block["base"])
        for uid in range(j*16,min(len(groups),j*16+16)):
            row = groups[uid]
            stripped = {k:v for k,v in row.items() if k not in ("pair","reason","candidates")}
            stripped["candidates"] = [{k:v for k,v in p.items() if k!="ride"} for p in row["candidates"]]
            same(stripped,expected[uid],"proposals changed after scoring")
            for p in row["candidates"]:
                probe(world(names[uid]),expected[uid],p,p["ride"],table)
        table.finish()
    return resolve_repair(groups,methods)


def files(work,args,name,permit,reg,evidence,*,inspect):
    k,phase = PHASE[name]
    start_doc,root,_ = release(work,args,k,permit)
    parent = start_doc["parent"]
    arm = "bank-"+name
    folder = b.path(work/"runs"/arm)
    repair = name.startswith("r")
    extra = {"proposals.z"} if repair else set()
    need({p.name for p in folder.iterdir()}==
         {"registration.json","evidence.json","pairs.z","scores.z"}|extra,"bank directory")
    cfg = b.record(folder/"registration.json",reg)
    expected = dict(arm=arm,code=REVISION,learn=pc.LEARN,seed=SEED,checker=args.checker,
                    permit=permit,parent=parent,cuda=root["cuda"],phase=phase,width=8,actors=16,forward=32)
    if repair:
        need(k!=3 or not start_doc["reuse"],"unnecessary second repair bank")
        expected["methods"] = ["uniform","margin"] if k==2 else ["margin"]
    else:
        expected["temperature"] = .8
    same(cfg,expected,"bank registration")
    doc = b.record(folder/"evidence.json",evidence)
    need(doc["source"]==reg and set(doc)=={"source","counts","tape","raw","scores"}|
         ({"plan","proposals"} if repair else set()) and set(doc["scores"])=={"raw","z"},
         "bank manifest")
    need(all(b.is_sha(x) for x in [doc["raw"],doc["scores"]["raw"]]+
             ([doc["proposals"]] if repair else [])),"raw digests")
    data = decode(folder/"pairs.z",doc["tape"],doc["raw"])
    same([g["uid"] for g in data],list(range(900)),"learn coverage")
    scores = decode(folder/"scores.z",doc["scores"]["z"],doc["scores"]["raw"],inspect=inspect)
    if repair:
        plan = decode(folder/"proposals.z",doc["plan"],doc["proposals"],inspect=inspect)
    if inspect:
        ids,world = worlds(work)
        if repair:
            counts = check_repair(ids,world,data,scores,plan,reg,expected["methods"])
        else:
            counts = check_samples(ids,world,data,scores,phase)
            need(counts["episodes"]==7200 and counts.get("comparisons",0)<=1800,"K limits")
        same(doc["counts"],counts,"bank accounting")
    gate = dict(**bound(work,args,arm),parent=parent,selection=permit,registration=reg,
                evidence=evidence,counts=doc["counts"],window=k,learn=pc.LEARN)
    return gate,data


def bank(work,args):
    return files(work,args,args.bank,args.permit,args.registration,args.evidence,inspect=True)[0]


def names(window,reuse=False):
    if window==3:
        return ("k2","k3","r2" if reuse else "r3")
    return (("k1",),("k1","k2"),("k2","r2"))[window]


def combine(pairs):
    owners = defaultdict(set)
    for name in ("k3","margin"):
        for t in pairs[name].values():
            owners[t["view"]].add(t["positive"])
    for name in ("k3","margin"):
        pairs["mix-"+name] = {i:p for i,p in pairs[name].items()
                              if owners[p["view"]]=={p["positive"]} and p["positive"]!=p["negative"]}


def support_ids(ordinary,pairs):
    ok = len(ordinary)>=32 and all(len(pool)>=16 for pool in pairs.values())
    return dict(ordinary=sorted(ordinary),contrasts={k:sorted(pool) for k,pool in pairs.items()},
                eligible=ok)


def pools(k,groups):
    ordinary,pairs = {},{}
    reference = next(iter(groups.values()))
    tasks = [q["task"] for q in reference]
    for name,data in groups.items():
        same([q["task"] for q in data],tasks,"same native tasks in the same order")
        if name.startswith("k"):
            pool = pairs[name] = {}
            for i,g in enumerate(data):
                if k<2 and name==("k1","k2")[k] and g["plain"] is not None:
                    ordinary[i] = g["rides"][g["plain"]]["ride"]
                if g["reason"]=="accepted":
                    p = g["pair"]
                    need(p["success"]["success"] and not p["alternative"]["success"],"K pair")
                    pool[i] = p
        else:
            for rule in (("uniform","margin") if k==2 else ("margin",)):
                pool = pairs[rule] = {}
                for i,g in enumerate(data):
                    if g["base"]["success"]:
                        ordinary[i] = g["base"]
                    if g["reason"][rule]=="accepted":
                        p = g["candidates"][g["pair"][rule]]
                        need(p["ride"]["success"] and not g["base"]["success"],"intervention pair")
                        pool[i] = p
    if k==3:
        combine(pairs)
    expected = ({"k1"},{"k1","k2"},{"k2","uniform","margin"},
                {"k2","k3","margin","mix-k3","mix-margin"})[k]
    need(set(pairs)==expected and all(r["success"] for r in ordinary.values()),"sources")
    for pool in pairs.values():
        for p in pool.values():
            positive = p["ride"] if "ride" in p else p["success"]
            need(0<=p["step"]<positive["steps"] and int(positive["commands"][p["step"]])==
                 p["positive"]!=p["negative"],"label position")
    return ordinary,pairs,support_ids(ordinary,pairs)


def survey(work,args,digest):
    k = args.window
    approved,root,item = release(work,args,k,args.permit)
    order = names(k,approved.get("reuse",False))
    need(len(args.seals)==len(order)==len(set(args.seals)),"bank count")
    inputs = {}
    for name,h in zip(order,args.seals,strict=True):
        mark = prior(work,args,"bank-"+name,h)
        expected,data = files(work,args,name,mark["selection"],mark["registration"],
                              mark["evidence"],inspect=False)
        same(mark,expected,"bank approval")
        same(mark["parent"]["architecture"],approved["parent"]["architecture"],"bank architecture")
        if PHASE[name][0]==k:
            same(mark["selection"],args.permit,"current bank")
        if k==3 and name=="r2":
            need(mark["selection"]==approved["prior"] and approved["reuse"],"exact W2 reuse")
        if PHASE[name][0]==k or name.startswith("r"):
            same(mark["parent"],approved["parent"],"current source policy")
        inputs[name] = data
    ordinary,pairs,scope = pools(k,inputs)
    arm = "support-"+str(k)
    full = b.record(work/"runs"/arm/"support.json",digest)
    same(full,dict(code=REVISION,arm=arm,permit=args.permit,parent=approved["parent"],inputs=args.seals,
                   checker=args.checker,seed=SEED,learn=pc.LEARN,window=k,**scope),"support manifest")
    gate = dict(**bound(work,args,arm),window=k,parent=approved["parent"],selection=args.permit,
                inputs=args.seals,support=digest,eligible=scope["eligible"],ordinary=len(ordinary),
                sizes={key:len(rows) for key,rows in pairs.items()})
    return gate,root,item,ordinary,pairs,scope


def support(work,args):
    return survey(work,args,args.support)[0]


class Stream:
    """Cycle over shuffled map indices, each with a distinct time stream."""
    def __init__(self,phase,key,size):
        self.count = size
        self.cycle = []
        self.permute = random.Random(b.seed(phase,key+"-order"))
        self.position = random.Random(b.seed(phase,key+"-time"))

    def pick(self):
        if not self.cycle:
            self.cycle = list(range(self.count))
            self.permute.shuffle(self.cycle)
        return self.cycle.pop()

    def state(self):
        return dict(n=self.count,left=self.cycle[:],order=self.permute.getstate(),time=self.position.getstate())


class Schedule:
    def __init__(self,mode,ordinary,pairs):
        self.k = stage(mode)
        pool,self.width = SLOTS[mode]
        self.streams = ("mix-k3","mix-margin") if pool=="mix" else (pool,)
        phase = "fresh"+str(self.k) if self.k else "kjoin"
        self.common = Stream(phase,"common",len(ordinary))
        self.ordinary = sorted((i,v["steps"]) for i,v in ordinary.items())
        self.pairs = {name:sorted(pairs[name].items()) for name in self.streams}
        self.extra = {name:Stream(phase,"comparison",len(rows)) for name,rows in self.pairs.items()}

    def state(self):
        extra = {name:gen.state() for name,gen in self.extra.items()}
        return dict(ordinary=self.common.state(),extra=extra if self.k else extra["k1"])

    def draw(self):
        rows = []
        for j in range(128-self.width):
            i,steps = self.ordinary[self.common.pick()]
            rows.append(("ordinary",i,self.common.position.randrange(steps)))
        digest = sha(rows)
        comparable = []
        for name in self.streams:
            gen = self.extra[name]
            for j in range(self.width//len(self.streams)):
                i,p = self.pairs[name][gen.pick()]
                rows.append((name if self.k else "contrast",i,p["step"]))
                if not self.k:
                    comparable.append((i,p["step"],gen.position.randrange(p["success"]["steps"])))
        if not self.k:
            digest = sha([rows[:96],comparable])
        return rows,digest


def training_clock(mode,data,receipts):
    rng = Schedule(mode,*data)
    initial = rng.state()
    usage = Counter()
    losses,norms = [],[]
    need(len(receipts)==512,"update budget")
    for i,row in enumerate(receipts):
        batch,common = rng.draw()
        need(len(batch)==128,"batch size")
        same((batch,common),(row["draw"],row["common"]),"training example order "+str(i))
        usage.update(x[0] for x in batch)
        keys = {"draw","common","norm","loss"}
        if i in (0,511):
            keys.add("gradient")
            need(b.is_sha(row["gradient"]),"gradient")
        need(set(row)==keys,"update fields")
        for name,out in (("loss",losses),("norm",norms)):
            x=row[name]
            need(type(x) is float and math.isfinite(x) and x>=0,name)
            out.append(x)
    need(max(norms)>0 and sum(usage.values())==65536,"budget and update")
    counts = dict(ordinary=(128-rng.width)*512)
    for k in rng.streams:
        counts[k if rng.k else "contrast"] = 512*(rng.width//len(rng.streams))
    same(dict(usage),counts,"training ratios")
    report = dict(index=1,counts=CLOCK,stats=counts,draws=sha([r["draw"] for r in receipts]),
                  mean_loss=math.fsum(losses)/512,nonzero=sum(x>0 for x in norms))
    return initial,rng.state(),report,sha([r["common"] for r in receipts])


def fit(work,args):
    import torch
    torch.set_num_threads(1)
    need(not torch.cuda.is_initialized(),"CPU only")
    k,mode = args.window,args.arm
    released = prior(work,args,"support-"+str(k),args.release)
    gate,root,base,ordinary,pairs,scope = survey(work,args,released["support"])
    same(released,gate,"support authorization")
    need(scope["eligible"],"not enough independent cards")
    parent = gate["parent"]
    cfg,entry = student(work,args,mode,args.registration,args.meta)
    lr = rate(mode)
    same(cfg,dict(arm=mode,seed=SEED,code=REVISION,learn=pc.LEARN,architecture=parent["architecture"],parent=parent,
                  permit=args.permit,checker=args.checker,cuda=root["cuda"],lr=lr,release=args.release,
                  composition=mode,inputs=args.seals,support=sha(scope),
                  steps=512,batch=128,clip=1,initial=cfg["initial"]),"fit registration")
    receipts = b.read_waves(entry)
    before,after,report,common = training_clock(mode,(ordinary,pairs),receipts)
    same(report,entry[2],"loss and draws")
    original = b.load_state(base)["model"]
    state = b.load_state(entry)
    same(state["counts"],CLOCK,"final counters")
    b.check_net(original,parent["architecture"])
    b.check_state(state,cfg["initial"],{"rate":lr},True,torch,architecture(cfg),512)
    same([(k,list(v.shape)) for k,v in original.items()],
         [(k,list(v.shape)) for k,v in state["model"].items()],"tensor names and shapes")
    need(b.logical(original)==parent["model"],"parent tensor identity")
    blank = dict(state={},param_groups=state["adam"]["param_groups"])
    expected = dict(model=parent["model"],adam=b.logical(blank),shuffle=b.logical(before),
                    counts=b.logical(dict(updates=0,examples=0)),queue=b.logical({}),
                    actions=b.logical(dict(index=0,mode=mode)))
    expected["global"] = root["initial"]["global"]
    same(cfg["initial"],expected,"fresh optimizer and streams")
    same(state["queue"],report["stats"],"usage counts")
    same(state["actions"],dict(index=512,mode=mode),"action clock")
    need(b.logical(after)==entry[1]["parts"]["shuffle"],"random stream terminal state")
    need(not torch.cuda.is_initialized(),"unexpected CUDA")
    auth = cc.marker(work,mode,args.checker,args.registration,None,entry,REVISION)
    return dict(**auth,source=parent,selection=args.permit,inputs=args.seals,release=args.release,
                learn=pc.LEARN,report=report,common=common,files=entry[1]["files"])


def validate_inventory(k,names):
    registered = ["k-pair"]
    for window in WINDOWS[1:k]:
        if any(arm in names for arm in window):
            registered.extend(window)
    same(names,registered,"full registered windows")


def permit_w3(proof,rank,initial):
    need(rank<initial and proof["arm"]!="k-pair","no reason for W3")


def schedule_test():
    need(len(ORDER)==17 and ORDER[5:7]==("i-ordered","k-pair") and
         len(ARMS)==len(set(ARMS))==11,"registered course")
    need(all(rate(arm)==(.00005 if arm=="slow8" else .0002) for arm in ARMS),"rates")
    need(all(SLOTS[a][1]==(32 if a=="k-pair" else 8) for a in ARMS),"pair counts")
    # Same artificial 56 K successes and 20 margin pivots with 36 ordinary exits
    # as the public trial. No files or networks are needed for this fixture.
    base = {i:{"steps":2} for i in range(20,56)}
    pairs = {"mix-k3":{i:{"step":0} for i in range(56)},
             "mix-margin":{i:{"step":0} for i in range(20)}}
    a,c = [Schedule(m,base,pairs) for m in ("mix8","slow8")]
    stamps = []
    for _ in range(512):
        d,common = a.draw()
        same((d,common),c.draw(),"mixture streams")
        same([v[0] for v in d],["ordinary"]*120+["mix-k3"]*4+["mix-margin"]*4,"4 plus 4")
        stamps.append(sha(d))
    same(a.state(),c.state(),"mixture terminal state")
    validate_inventory(2,["k-pair"])
    validate_inventory(3,["k-pair",*WINDOWS[2]])
    permit_w3({"arm":"old8"},(-2.,8),(-1.,7))
    count=0
    for arch in ("d4","direction"):
        base = dict(architecture=arch,cuda={})
        parent = dict(model="a"*64,counts=CLOCK)
        cfg = dict(arm="i-ordered",code=CURRICULUM,checker=KI,learn=pc.LEARN,seed=SEED,
                   architecture=arch,parent=parent,nomination="-",deck="b"*64,seal="c"*64,
                   initial=dict(model=parent["model"]),sizes=[577,577,577,900],cuda={},temperature=.8,
                   lr=.000025,width=8,mode="ordered",accumulate=True,epochs=2)
        tip=dict(groups=2631,rides=21048,waves=86,updates=166)
        same(check_course(cfg,parent,base,tip),arch,"curriculum architecture")
        alt="d4" if arch=="direction" else "direction"
        for key,bad in (("architecture",alt),("checker","d"*64),("accumulate",False),
                        ("mode","mixed"),("epochs",1),("initial",dict(model="d"*64))):
            try:
                check_course(dict(cfg,**{key:bad}),parent,base,tip)
            except ValueError:
                count+=1
            else:
                raise ValueError("unrejected curriculum mutation")
    for action in (lambda:check_course(cfg,parent,base,dict(tip,waves=85)),
                   lambda:check_course(cfg,parent,base,dict(tip,updates=173)),
                   lambda:validate_inventory(2,[]),
                   lambda:validate_inventory(2,["k-pair","old8"]),
                   lambda:validate_inventory(3,["k-pair","uniform8","margin8"]),
                   lambda:permit_w3(dict(arm="k-pair"),(-2.,7),(-1.,7)),
                   lambda:permit_w3(dict(arm="old8"),(-1.,8),(-1.,7)),
                   lambda:architecture(dict(cfg,parent=dict(parent,architecture=alt))),
                   lambda:rate("mix32")):
        try:
            action()
        except ValueError:
            count+=1
        else:
            raise ValueError("unrejected course or window mutation")
    print("MIX",sha(stamps),"512 ordinary + pairs",count,"additional rejections")
    return count


def synthetic():
    """A three-cell resource junction. Scores and observations derive from separate fixtures."""
    import copy
    import numpy as np
    def toy(name,grid,fuel):
        return pc.World(dict(grid=[grid],name=name,fuel=fuel,health=5))
    def path(n,service=False):
        return dict(commands="1"*n,steps=n,status="SUCCESS",success=True,bumps=0,repeats=0,diagonal=0,
                    refuels=int(service),repairs=0,services=[[1,"F"]] if service else [],actual_return=1.)
    a,x,y = toy("toy-a","AFB",1),toy("toy-b","A..B",3),toy("toy-c","A.B",2)
    ws = {w.name:w for w in (a,x,y)}
    win = path(2,True)
    miss = dict(commands="0",steps=1,status="EMPTY",success=False,bumps=1,repeats=0,diagonal=0,
                refuels=0,repairs=0,services=[],actual_return=0.)
    example = dict(task=a.task(a.goal),uid=0,rides=[],reason="accepted")
    left = sha([[".F?"],["###","#.F","###"],[0,0],2,0,1,None,None,None])
    right = sha([[".FB"],["###",".FB","###"],[1,0],1,0,0,None,"EAST",True])
    v = np.array([.1,0]+[-100]*6,dtype="<f4")
    t = np.array([0,100]+[-100]*6,dtype="<f4")
    score = [[left,v.tobytes().hex()],[right,t.tobytes().hex()]]
    log = dict(samples=[score],pairs=[score],differences=[])
    for j in range(8):
        gen = np.random.Generator(np.random.PCG64(b.seed("k","action","0."+str(j))))
        eps = gen.gumbel(size=8)
        good = eps[1] > eps[0]+.125
        if good:
            gen.gumbel(size=8)
        example["rides"].append(dict(ride=win if good else miss,last=0 if good else None,
                                     greedy="01" if good else "0",noise=sha(gen.bit_generator.state)))
    pick = next(i for i,r in enumerate(example["rides"]) if r["ride"]["success"])
    pair = dict(member=pick,step=0,positive=1,negative=0,view=left,scores=score[0][1],
                success=win,alternative=miss)
    example.update(plain=pick,pick=pick,pair=pair)
    test = lambda items,traces: check_samples([a.name],ws.get,items,traces)
    counts = test([example],log)
    need(counts["episodes"]==8 and counts["accepted"]==1 and counts["comparisons"]==2,"synthetic budget")
    rejected = 0
    for case in ("command","score","missing","extra","duplicate","RNG","divergence","wrong member","wrong choice"):
        traces = copy.deepcopy(log)
        samples = [copy.deepcopy(example)]
        head,src = samples[0],traces["samples"][0]
        if case=="command":
            head["rides"][pick]["ride"]["commands"]="01"
        elif case=="score":
            src[0][1]=src[1][1]
        elif case=="missing":
            src.pop()
        elif case=="extra":
            src.append(["0"*64,src[0][1]])
        elif case=="duplicate":
            src.append(src[0])
        elif case=="RNG":
            head["rides"][pick]["noise"]="a"*64
        elif case=="divergence":
            head["rides"][pick]["last"]=None
        elif case=="wrong member":
            head["pick"]=(pick+1)%8
        else:
            head["pair"]["negative"]=2
        try:
            test(samples,traces)
        except ValueError:
            rejected += 1
        else:
            raise ValueError("undetected change "+case)
    shifted = copy.deepcopy(example)
    shifted["pair"]["positive"]=4
    shifted["reason"]="conflict"
    outcomes([shifted,dict(example,reason="conflict")])
    # A two-cell policy intervention. The first score tie is resolved by move ordinal.
    fixture = dict(step=0,positive=1,negative=0,view=left,scores=score[0][1],gap=float(v[0]))
    methods = ["uniform","margin"]
    plan = dict(task=example["task"],uid=0,base=miss,distinct=1,
                selected={"uniform":[0],"margin":[0]},candidates=[fixture])
    probes = [dict(plan,candidates=[dict(fixture,ride=win)],pair=dict(uniform=0,margin=0),
                   reason=dict(uniform="accepted",margin="accepted"))]
    blocks = [dict(base=score[:1],extra=score[1:])]
    manifest = dict(rows=[plan],source=left,score_hash=sha([dict(base=score[:1])]))
    def replay(group,log,proposals):
        return check_repair([a.name],ws.get,group,log,proposals,left,methods)
    result = replay(probes,blocks,manifest)
    need(result["unique_probes"]==1 and result["positions"]==2 and result["probe_steps"]==2,
         "probe sharing")
    same(choices(0,{k:{"gap":float(k//2)} for k in range(13)},["margin"])["margin"],
         list(range(8)),"gap ties")
    tied = np.array([0,0]+[-100]*6,dtype="<f4")
    p = proposal(a,0,probes[0],Scores([(left,tied.tobytes().hex())]),methods)
    need(p["candidates"][0]["positive"]==1 and p["candidates"][0]["gap"]==0,"tied actions")
    for case in range(7):
        groups,logs,plans = copy.deepcopy(probes),copy.deepcopy(blocks),copy.deepcopy(manifest)
        rec = groups[0]
        if case==0:
            plans["rows"][0]["distinct"] += 1
        elif case==1:
            rec["candidates"][0]["positive"] = 3
        elif case==2:
            rec["candidates"][0]["ride"]["commands"] = "01"
        elif case==3:
            rec["reason"]["margin"] = "failed"
        elif case==4:
            logs[0]["extra"].append(["a"*64,score[0][1]])
        elif case==5:
            rec["pair"]["uniform"] = 1
        else:
            rec["selected"]["margin"] = []
        try:
            replay(groups,logs,plans)
        except ValueError:
            rejected += 1
        else:
            raise ValueError("unrejected probe mutation")
    base = {i:win for i in range(32)}
    pool = {i:pair for i in range(16)}
    need(support_ids(base,{"k1":pool})["eligible"] and
         not support_ids(dict(list(base.items())[1:]),{"k1":pool})["eligible"] and
         not support_ids(base,{"k1":dict(list(pool.items())[1:])})["eligible"],"support edge")
    trial = {"k3":pool,"margin":{0:dict(pair,positive=2)}}
    combine(trial)
    need(not trial["mix-k3"] and not trial["mix-margin"] and len(trial["k3"])==16,"mixture conflicts")
    pairs = {k:pool for k in ("k1","k2","k3","uniform","margin","mix-k3","mix-margin")}
    common = {}
    for mode in ARMS:
        clock = Schedule(mode,base,pairs)
        fixed = clock.state()
        receipts = []
        for j in range(512):
            draw,h = clock.draw()
            row = dict(draw=draw,common=h,loss=1.,norm=.5)
            if j in (0,511):
                row["gradient"] = "b"*64
            receipts.append(row)
        before,after,report,key = training_clock(mode,(base,pairs),receipts)
        group = stage(mode),SLOTS[mode][1]
        same(key,common.setdefault(group,key),"shared draws")
        same((before,after),(fixed,clock.state()),"stream checkpoints")
        need(report["nonzero"]==512,"update clock")
        receipts[0]["draw"][0] = ("ordinary",900,0)
        try:
            training_clock(mode,(base,pairs),receipts)
        except ValueError:
            rejected += 1
        else:
            raise ValueError("draw mutation")
    rejected += schedule_test()
    print("SYNTHETIC",len(ARMS),"arms",rejected,"rejected",sha(result),sha(sorted(common.values())))


def parse(argv):
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("command",choices=("start","bank","support","fit"))
    cli.add_argument("lane",choices=("alpha","beta"))
    cli.add_argument("pin")
    cli.add_argument("checker")
    cli.add_argument("item")
    cli.add_argument("hashes",nargs="+")
    cli.add_argument("--publish",action="store_true")
    args = cli.parse_args(argv)
    need(args.pin==REVISION and b.is_sha(args.checker),"checker revision")
    if args.command=="fit":
        args.arm = args.item
        args.window = stage(args.arm)
        fields = ("permit","csv","release","registration","meta")
    elif args.command=="bank":
        need(args.item in PHASE,"bank ID")
        args.bank = args.item
        args.arm = "bank-"+args.item
        args.window = PHASE[args.bank][0]
        fields = ("permit","registration","evidence")
    else:
        need(args.item in ("0","1","2","3"),"window")
        args.window = int(args.item)
        args.arm = args.command+"-"+args.item
        fields = ("permit","csv","support") if args.command=="support" else (
            ("registration","gate") if args.window<2 else ("slate","permit","pin14","checker14"))
    need(len(fields)==len(args.hashes),"arguments")
    for field,value in zip(fields,args.hashes,strict=True):
        if field=="csv":
            args.seals = value.split(",")
            need(all(map(b.is_sha,args.seals)) and len(args.seals)==(1,2,2,3)[args.window],"bank list")
        else:
            need(b.is_sha(value),"required SHA "+field)
            setattr(args,field,value)
    return args


def main():
    need(sys.flags.isolated and sys.flags.dont_write_bytecode,"run with -I -B")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if sys.argv[1:]==["--synthetic"]:
        synthetic()
        return
    args = parse(sys.argv[1:])
    need(CONTROL.name=="control" and b.ROOT.name=="E-0116" and b.ROOT==CONTROL.parent and
         b.digest(b.raw(Path(__file__).absolute()))==args.checker,"verifier location and version")
    work = b.path(b.ROOT/"exec"/args.lane)
    dest = b.path(work/"gates"/args.arm/"0001.json")
    if args.publish:
        need(not os.path.lexists(dest),"already issued")
    for version,pin in (("r010",pc.COURSE),("r011",pc.PRACTICE),("r012",CURRICULUM),("r013",REVISION)):
        pc.pin(work,version,pin)
    b.raw(CONTROL/"review_stage.py",pc.STAGE)
    b.raw(CONTROL/"review_choice.py",pc.CHOICE)
    recipe = json.loads(b.raw(work/"code/r013/recipe.json"))
    same(recipe["windows"],WINDOWS,"registered candidate order")
    operation = {"start":start,"bank":bank,"support":support,"fit":fit}[args.command]
    gate = operation(work,args)
    subset(gate,bound(work,args,args.arm),"output identity")
    if args.publish:
        b.raw(Path(__file__).absolute(),args.checker)
        b.raw(CONTROL/"review_curriculum.py",KI)
        b.publish(dest,pack(gate))
    stats = ("counts","model","common","report","eligible","ordinary","sizes","reuse")
    print("APPROVED" if args.publish else "VERIFIED",sha(gate),args.arm,
          pack({k:gate[k] for k in stats if k in gate}).decode(),flush=True)


if __name__=="__main__":
    main()
