"""Native teacher search; every changed continuation runs from its physically replayed prefix."""
from concurrent.futures import ProcessPoolExecutor
from core42 import *
from experts42 import Experts
from maze.grid import wave

NEXPERT=4
def route_record(base,dist,machines,schedule,prefix):
    env=fresh(base);acts=[];min_d=dist[env.position];positions={env.position}
    switch,expert=schedule[-1]
    assert len(prefix)==switch
    while env.status is Status.RUNNING:
        step=env.steps
        a=int(prefix[step]) if step<switch else machines.action(expert,BlindView.observe(env.view))
        acts.append(str(a));env.step(MOVES[a]);positions.add(env.position);min_d=min(min_d,dist[env.position])
    if env.steps<=switch:raise ValueError("unreached switch")
    return dict(schedule=schedule,moves="".join(acts),steps=env.steps,status=env.status.name,
                success=int(env.status is Status.SUCCESS),refuels=env.refuels,repairs=env.repairs,
                closest=min_d,last=dist[env.position],unique=len(positions))

def singles(job):
    c,subset=job;base=make(c);dist={p:d for p,d,_ in wave(base.level.grid,[base.level.goal])}
    records=[route_record(base,dist,Experts(),[[0,j]],"") for j in range(NEXPERT)]
    return dict(name=c["name"],family=c["family"],subset=subset,routes=records)

def options(base,parent,machines):
    env=fresh(base);start,old=parent["schedule"][-1]
    pairs=[]
    for step,ch in enumerate(parent["moves"]):
        if step>start+160:break
        if step>start:
            v=BlindView.observe(env.view);mask=legal(v)
            assert machines.action(old,v)==int(ch)
            actions=[machines.action(k,v) for k in range(NEXPERT)]
            if not all(mask[a] for a in actions):raise RuntimeError("expert proposed illegal move")
            readings=[r for r in (v.fuel_distance,v.repair_distance) if r is not None]
            distinct=set(actions)
            if len(distinct)>1 and (mask.sum()>=3 or (readings and min(readings)<=3)
                                   or any(reveals(v)[a]>0 for a in distinct)):
                seen={int(ch)}
                for j,a in enumerate(actions):
                    if a not in seen:pairs.append((step,j));seen.add(a)
        env.step(MOVES[int(ch)])
    if len(pairs)<=6:return pairs,len(pairs)
    ids=np.linspace(0,len(pairs)-1,6,dtype=int)
    return [pairs[i] for i in ids],len(pairs)

def search(job):
    c,singles=job;base=make(c);dist={p:d for p,d,_ in wave(base.level.grid,[base.level.goal])}
    roots=singles["routes"];wins=[r for r in roots if r["success"]]
    result=dict(name=c["name"],family=c["family"],subset=singles["subset"],single=bool(wins),
                new=False,trials=[],expanded=[],winner=None)
    if wins:
        result["winner"]=roots[0] if roots[0]["success"] else min(wins,key=lambda r:(r["steps"],r["schedule"]))
        return result
    # Reuse pure proposal queries while enumerating points; each scored trip receives fresh actors.
    machines=Experts()
    for depth in (1,2):
        layer=[]
        for parent in roots:
            pairs,n=options(base,parent,machines)
            result["expanded"].append(dict(schedule=parent["schedule"],eligible=n,examined=pairs))
            for step,j in pairs:
                r=route_record(base,dist,Experts(),parent["schedule"]+[[step,j]],parent["moves"][:step])
                layer.append(r)
        result["trials"].extend(layer)
        wins=[r for r in layer if r["success"]]
        if wins:
            result["winner"]=min(wins,key=lambda r:(r["steps"],r["schedule"]))
            result["new"]=True;break
        if not layer:break
        roots=[];seen=set()
        for r in sorted(layer,key=lambda a:(a["closest"],a["last"],-a["unique"],a["steps"],a["schedule"])):
            if r["moves"] in seen:continue
            roots.append(r);seen.add(r["moves"])
            if len(roots)>=3:break
    return result

def archive(out,name,jobs,fn,pool):
    count=0
    with (out/name).open("x",encoding="utf-8") as f:
        for record in pool.map(fn,jobs,chunksize=1):
            f.write(json.dumps(record)+"\n");f.flush();count+=1
    print(name,count,flush=True)

def labels(job):
    c,row,index,out=job
    winner=row["winner"]
    rec=dict(name=c["name"],family=c["family"],i=index,subset=row["subset"],new=row["new"],
             success=winner is not None)
    if winner is None:return rec
    env=make(c);machines=Experts();agent=Policy(model())
    features=[];priors=[];masks=[];keys=[];ys=[];old=[];owners=[]
    schedule=dict(winner["schedule"]);active=0
    for step,ch in enumerate(winner["moves"]):
        if step in schedule:active=schedule[step]
        v=BlindView.observe(env.view);a=machines.action(active,v)
        x,b,m=agent.inputs(v)
        if a!=int(ch) or not m[a]:raise ValueError((c["name"],step,"teacher mismatch"))
        features.append(x.astype(np.float16));priors.append(b);masks.append(m);ys.append(a);owners.append(active)
        keys.append(np.frombuffer(key(v),np.uint8));old.append(int(b.argmax()));env.step(MOVES[a])
    assert env.status is Status.SUCCESS and env.steps==winner["steps"] and env.refuels==winner["refuels"] and env.repairs==winner["repairs"]
    dest=out/f"route-{index:04}.npz"
    np.savez_compressed(dest,x=np.stack(features),b=np.stack(priors),m=np.stack(masks),y=np.asarray(ys,np.int8),
                        keys=np.stack(keys),base=np.asarray(old,np.int8),owner=np.asarray(owners,np.int8))
    rec.update(steps=env.steps,off_base=sum(a!=b for a,b in zip(ys,old)),sha256=sha(dest),schedule=winner["schedule"])
    return rec

def run(tag,out,pool):
    data=panel()
    if tag=="S01":
        save(out/"split.json",dict(held=[c["name"] for c,s in data if s=="held"],fit=[c["name"] for c,s in data if s=="fit"]))
        archive(out,"singles.jsonl",data,singles,pool)
        rr=lines(out/"singles.jsonl")
        scores=[sum(r["routes"][j]["success"] for r in rr) for j in range(NEXPERT)]
        save(out/"summary.json",dict(scores=scores,union=sum(any(t["success"] for t in r["routes"]) for r in rr)))
    elif tag=="S02":
        rs={r["name"]:r for r in lines(RUN/"S01/singles.jsonl")}
        archive(out,"search.jsonl",[(c,rs[c["name"]]) for c,s in data],search,pool)
        rr=lines(out/"search.jsonl");result={}
        for subset in ("fit","held","all"):
            seq=[r for r in rr if r["subset"]==subset or subset=="all"]
            result[subset]=dict(n=len(seq),union=sum(r["single"] for r in seq),success=sum(r["winner"] is not None for r in seq),
              new=sum(r["new"] for r in seq),trials=sum(len(r["trials"]) for r in seq),
              switches1=sum(r["new"] and len(r["winner"]["schedule"])==2 for r in seq),
              switches2=sum(r["new"] and len(r["winner"]["schedule"])==3 for r in seq))
        save(out/"summary.json",result);print(result,flush=True)
    else:
        rs={r["name"]:r for r in lines(RUN/"S02/search.jsonl")}
        archive(out,"labels.jsonl",[(c,rs[c["name"]],i,out) for i,(c,s) in enumerate(data)],labels,pool)
        result={}
        for s in ("fit","held"):
            cnt={};steps=0
            for r in lines(out/"labels.jsonl"):
                if not r["success"] or r["subset"]!=s:continue
                with np.load(out/f"route-{r['i']:04}.npz") as z:
                    steps+=len(z["y"])
                    for k,y in zip(z["keys"],z["y"]):
                        a=cnt.setdefault(k.tobytes(),{});a[int(y)]=a.get(int(y),0)+1
            mixed=[a for a in cnt.values() if len(a)>1]
            result[s]=dict(steps=steps,unique=len(cnt),conflicting=len(mixed),
                           conflict_steps=sum(sum(a.values()) for a in mixed),
                           irreducible_errors=sum(sum(a.values())-max(a.values()) for a in mixed))
        save(out/"conflicts.json",result)
