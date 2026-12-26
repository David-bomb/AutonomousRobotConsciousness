from verified109 import *
from offline109 import oldfile
from collections import defaultdict, Counter
from types import SimpleNamespace
import random,dataclasses,types,math
from unittest.mock import patch
import numpy as np
RETRY=F/"greedy-retry"
MAPS=F/"achieved-goals"
ACT=F/"action-returns"
def target_bank(arm):
    if arm!="new":return read(oldfile(MAPS/"train.json")),read(oldfile(MAPS/"sources.json"))
    m=read(oldfile(G/"material/confirmed/groups-relabeled.json"))
    return m["bank"],m["sources"]
def cases(arm):
    return read(K/"decisions"/(native_arm(arm)+".json"))["cases"]
def decision_selection():
    from protocol import course
    rng=SimpleNamespace()
    old=(F/"runs/grpo-g4-grpo-s95002-family-fixed-r2/groups.jsonl")
    stream=bytearray()
    for p in sorted((G/"A/generations").glob("*/COMMIT")):
        x=p.parent/"receipt.json"
        filesame(oldfile(x),oldfile(p).read_text())
        stream.extend(filesame(oldfile(p.parent/"groups.jsonl"),read(x)["segment"]).read_bytes())
    for arm in ("old","new"):
        goals,prov=target_bank(arm)
        fake=K/"decisions"/arm
        raw=oldfile(old).read_bytes() if arm=="old" else bytes(stream)
        file=fake/"runs/source/groups.jsonl"
        obj(file,raw)
        def select(p):
            if p==MAPS/"train.json":return goals
            if p==MAPS/"sources.json":return prov
            return read(oldfile(p))
        ns=dict(defaultdict=defaultdict,FOLDER=V.parent,MAPS=MAPS,SOURCE="source",HERE=fake,course=course,
                random=random,json=json,read=select)
        extract(source("action_returns.py"),["cases"],ns)
        sample=ns["cases"](18)
        index=[v for _,v in sample]
        check(len({c["id"] for c in index})==len(index)==360,"Decision count")
        if arm=="old":check(index==read(oldfile(ACT/"training-cases.json"))["cases"],"Decision history")
        else:
            origin=read(K/"decisions/old.json")["cases"]
            print("decision tasks changed",sum(a["id"]!=b["id"] for a,b in zip(index,origin)),
                  "prefix changes",sum(a["prefix"]!=b["prefix"] for a,b in zip(index,origin)),flush=True)
        bind(K/"decisions"/(arm+".json"),dict(cases=index,bank=sha(pack(goals)),stream=sha(raw),code=digest(F/"action_returns.py")))

def runtime(torch):
    import protocol,objectives
    from protocol import course
    from policy_impl import batch,encode,Navigator
    from runtime import tensors
    from paired_curriculum import CFG
    from alternatives import PolicyLearner
    ns=dict(torch=torch,course=course,random=random,defaultdict=defaultdict,update=objectives.update,batch=batch,
            logps=objectives.logps,token_loss=objectives.token_loss,WIDTH=16,tensors=tensors,encode=encode,
            SEED=SEED,PolicyLearner=PolicyLearner,CFG=CFG,DONORS=protocol.DONORS,HERE=F,read=read,digest=digest)
    extract(source("measure.py"),["initialize"],ns)
    extract(source("protocol.py"),["Schedule"],ns)
    extract(source("night.py"),["collect"],ns)
    extract(source("pooled_groups.py"),["partition","fit_pooled"],ns)
    ns.update(np=np,OUT=ACT,dataclass=dataclasses.dataclass)
    extract(source("decision_course.py"),["DecisionRide","choose","panel","decision_loss","fit"],ns)
    check(digest(F/"objectives.py")==read(C/"training-registration.json")["method_code"] and
        digest(F/"decision_course.py")==read(ACT/"training-registration.json")["code"]["decision_course.py"] and
        sha(source("night.py").encode())==read(ACT/"training-registration.json")["code"]["night.py"] and
        digest(F/"leader_family.py")==read(C/"training-registration.json")["driver"] and
        digest(F/"achieved34_rollout_pool.py")==read(F/"achieved34-rollout/registration.json")["driver"],"Contract")
    return SimpleNamespace(**ns,obj=objectives,model=Navigator)

def course_of(e,tag,arm,check_only=False):
    rec=mount()["branches"][tag]
    bounds=sorted(int(b) for b in rec["points"] if int(b)<=rec["selected"])
    configs=[rec["points"][str(b)]["config"]["config"] for b in bounds]
    cfg=configs[0]
    check(all(v==dict(cfg,budget=b) for v,b in zip(configs,bounds)),"Cfg variation")
    orig=cfg["origin"]
    tasks=read(oldfile(F/"train-pools.json"))
    native=read(oldfile(V))
    seed=cfg["seed"]
    mode="single"
    front=None
    index={}
    if tag=="H33":
        mode="pool"
        tasks.update(native)
        ns=dict(Schedule=e.Schedule,random=random,defaultdict=defaultdict,OUT=RETRY,read=read,digest=digest)
        extract(source("retry_course.py"),["RetrySchedule"],ns)
        q=ns["RetrySchedule"](tasks,seed)
        donor=path("H29") if arm=="hist" else K/"frozen"/("H29-"+arm)/"2048/weights.pt"
        if not check_only and arm=="hist":donor=K/"frozen/H29-hist/2048/weights.pt"
        front=cfg["selection_sha"]
    else:
        bank,_=target_bank(arm)
        merged=dict(**native,**{"goal-"+k:v for k,v in bank.items()})
        if orig=="grpo":
            mode="decision"
            donor=path("B12")
            pick=cases(arm)
            index={v["id"]:v for v in pick}
            ns=dict(OUT=ACT,Schedule=e.Schedule,random=random,read=lambda _:dict(cases=pick))
            extract(source("decision_course.py"),["DecisionSchedule"],ns)
            q=ns["DecisionSchedule"](tasks,seed)
            front=sha(pack(pick))
        else:
            tasks.update(merged)
            tag0="R28" if orig=="family28" else "R34"
            check(orig in ("family28","achieved34-rollouts"),orig)
            donor=teacher(tag0,arm)
            if orig!="family28":mode="pool"
            if check_only:
                oldsrc=C if orig=="family28" else F/"achieved34-rollout"
                labels=read(filesame(oldsrc/"calibration-result.json",cfg["frontier"]))["labels"]
            else:
                x=read(K/"first"/arm/"result.json")
                labels=x["labels"]["old" if orig=="family28" else "new"]
            front=sha(pack(labels))
            ns=dict(OUT=C,Schedule=e.Schedule,random=random,FRONT="leader-native-frontier",read=lambda _:dict(labels=labels))
            extract(source("leader_family.py"),["NativeFamilySchedule"],ns)
            q=ns["NativeFamilySchedule"](tasks,seed)
        if not check_only:check(all("train" in r["name"] for z in merged.values() for r in z),"Train")
    if mode=="decision":
        lookup={r["task_id"]:r for pool in merged.values() for r in pool}
        rows={k:lookup[k] for k in index}
    else:rows={r["task_id"]:r for pool in tasks.values() for r in pool}
    def begin():
        if mode!="decision":
            q.begin_block(dict(cfg,course="leader-native-frontier") if orig=="achieved34-rollouts" else cfg)
    begin()
    if check_only or (arm=="hist" and tag!="H33"):check(digest(donor)==rec["initial"],"Donor")
    return SimpleNamespace(q=q,mode=mode,seed=seed,donor=donor,rows=rows,index=index,cfg=cfg,configs=configs,
       steps=bounds,width=cfg["group"],batch=cfg.get("starts_per_batch",1),lr=cfg.get("learning_rate",.0001),
       method=cfg["method"],arm=arm,tag=tag,front=front,bank=sha(pack(tasks)),row_hash=sha(pack(rows)))

def normalized(q):
    fields=vars(q).copy()
    for k,obj in vars(q).items():
        if isinstance(obj,random.Random):fields[k]=obj.getstate()
    fields["rng"]={k:v.getstate() for k,v in q.rng.items()}
    fields["weak"]=sorted(q.weak)
    return fields

def historical(e,tag):
    from archive109 import oldstate
    c=course_of(e,tag,"hist",True)
    rec=mount()["branches"][tag]
    root=D/rec["path"]
    rng=random.Random(c.seed+1)
    g=s=u=0
    history={}
    pending=[]
    results={}
    counts=Counter()
    idx=read(I/"impact.json")["branches"][selected[tag]["branch"]] if tag!="H33" else {}
    gone={r["group"] for r in idx.get("items",[]) if r["accepted"]}
    h=hashlib.sha256()
    with oldfile(root/"groups.jsonl").open("rb") as tape:
        for b in c.steps:
            while s<b:
                raw=tape.readline()
                h.update(raw)
                r=json.loads(raw)
                t,k=c.q.next()
                g+=1
                check((t,k,g)==(r["task"],r["kind"],r["group"]),(tag,t,k,g,r["task"],r["kind"]))
                rides=r["rides"]
                check(len(rides)==c.width and r["wins"]==sum(v["success"] for v in rides) and
                    all(v["name"]==c.rows[t]["name"] for v in rides),tag+" row")
                if r["wins"]<c.width:c.q.weak.add(t)
                lengths=[v["steps"] for v in rides]
                s+=sum(lengths)
                check(s==r["commands"] and r["accepted"]==e.obj.accepted(c.method,rides),"Counter")
                if c.mode=="decision":
                    rng.getrandbits(52)
                    seq=c.index[t]["prefix"]
                    check(all(z["commands"].startswith(seq+str(i%8)) for i,z in enumerate(rides)),"Decision")
                if r["accepted"]:
                    pending.extend(lengths)
                    adv=e.obj.advantages([z["actual_return"] for z in rides],c.method,t,history)
                    counts["accepted"]+=1
                    if g in gone:counts.update(gone=1,zero_adv=int(not any(adv)))
                if pending and (len(pending)>=c.width*c.batch or s>=b):
                    if c.mode=="decision":
                        n=len(pending)//32
                        for _ in range(4):rng.shuffle(list(range(n)))
                        u+=4*math.ceil(n/4)
                    elif c.mode=="pool":
                        for _ in range(2):e.partition([range(n) for n in pending],rng,len(pending)//4)
                        u+=len(pending)//2
                    else:
                        width=len(pending) if c.method=="gspo" else sum(pending)
                        for _ in range(2):rng.shuffle(list(range(width)))
                        u+=2*math.ceil(width/(4 if c.method=="gspo" else 48))
                    pending=[]
                check(u==r["updates"],(tag,g,u,r["updates"]))
            end=rec["points"][str(b)]
            check(not pending and (g,s,u,h.hexdigest())==(end["groups"],end["commands"],end["updates"],end["prefix"]),tag)
            results[b]=dict(groups=g,commands=s,updates=u,prefix=h.hexdigest(),counts=dict(counts),queue=fingerprint(normalized(c.q)),shuffle=fingerprint(rng.getstate()))
    if rec["full_at"]==c.steps[-1]:
        st=oldstate(oldfile(root/"state.pt"))
        check(st["rng"]==rng.getstate() and normalized(st["schedule"])==normalized(c.q) and st["history"]==history,tag+" endpoint")
    print(tag,g,s,u,dict(counts),flush=True)
    return dict(points=results,legacy_endpoint_checked=rec["full_at"]==c.steps[-1])
if __name__=="__main__":
    torch=setup()
    e=runtime(torch)
    decision_selection()
    table={k:historical(e,k) for k in ["H33",*selected]}
    bind(K/"history.json",dict(script=digest(Path(__file__)),archive=digest(SEAL),traces=table))
