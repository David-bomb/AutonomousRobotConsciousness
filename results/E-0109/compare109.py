"""Paired comparisons on E-0018 only. Do not select any checkpoint."""
from inventory109 import *
from collections import defaultdict, Counter
import itertools
OUT=K/"comparisons"
DEV_NAMES={v["name"] for v in lines(oldfile(DEV))}
def panel(rides,score):
    table={r["name"]:r for r in rides}
    wins={k for k,v in table.items() if v["success"]}
    check(len(rides)==100 and set(table)==DEV_NAMES and len(wins)==score,"dev panel")
    return table,wins
def difference(a,b):
    d,x=a
    e,y=b
    return dict(a=len(x),b=len(y),shared=len(x&y),gained=sorted(y-x),lost=sorted(x-y),
        identical=sum(d[k]["commands"]==e[k]["commands"] for k in d),
        changed={k:dict(before=d[k]["status"],after=e[k]["status"]) for k in sorted(d) if d[k]["status"]!=e[k]["status"]})
def commonprefix(a,b):
    return next((i for i,(l,r) in enumerate(zip(a,b)) if l!=r),min(len(a),len(b)))
def streamdiff(a,b):
    info={}
    for k,fn in [("tasks",lambda v:(v["task"],v["kind"])),("actions",lambda v:tuple(r["commands"] for r in v["rides"])),
          ("rewards",lambda v:tuple(r["actual_return"] for r in v["rides"])),("optimizer",lambda v:(v["updates"],v["mean_loss"],v["max_grad"]))]:
        x=list(map(fn,a))
        y=list(map(fn,b))
        z=commonprefix(x,y)
        info[k]=dict(identical=sum(l==r for l,r in zip(x,y)),compared=min(len(x),len(y)),first_change=(z+1 if z<min(len(x),len(y)) else None),same=x==y)
    return info
def net_stats(a,b):
    import torch
    check(a.keys()==b.keys(),"same model")
    diff=[x.cpu().double()-b[k].cpu().double() for k,x in a.items()]
    return dict(same=all(torch.equal(x,b[k]) for k,x in a.items()),different=sum(int(v.count_nonzero()) for v in diff),
         parameters=sum(v.numel() for v in diff),l2=sum(float(v.square().sum()) for v in diff)**.5,maximum=max(float(v.abs().max()) for v in diff))
def compare(tag):
    a=mount()["branches"][tag]
    root=D/a["path"]
    main=a["selected"]
    online=tag not in ("S37","H29","S38")
    arms={arm:BR/(tag+"-"+arm) for arm in ARMS if (BR/(tag+"-"+arm)/"closed.json").exists()}
    data={arm:read(p/"closed.json") for arm,p in arms.items()}
    for arm,home in arms.items():
        check(read(K/"checked"/(home.name+".json"))["end"]==digest(home/"closed.json"),"Replay check "+home.name)
    reg={k:read(p/"registration.json") for k,p in arms.items()}
    cases=[("archive",x)for x in arms]
    if "new" in arms and "old" in arms:cases.append(("old","new"))
    comparison={}
    indicators={}
    if online:
        with oldfile(root/"groups.jsonl").open("rb") as f:actual=[json.loads(line) for line in itertools.islice(f,max(p["groups"] for p in a["points"].values()))]
        tapes=dict(archive=actual,**{x:[json.loads(line) for line in tape(p)] for x,p in arms.items()})
        if tag in selected:
            imp=read(oldfile(I/"impact.json"))["branches"][selected[tag]["branch"]]["items"] if name(I/"impact.json") in mount()["files"] else read(I/"impact.json")["branches"][selected[tag]["branch"]]["items"]
            chosen=[v for v in imp if v["accepted"] and v["group"]<=a["points"][str(main)]["groups"]]
            indicators=dict(selected[tag],groups=[v["group"] for v in chosen],zero=sum(v["all_zero_advantages"] for v in chosen),
               historical=len(chosen),affected_at_update="Batch and individual contribution are different. Only full strict old vs new paired changes are measured.")
            check(indicators["historical"]==read(K/"history.json")["traces"][tag]["points"][str(main)]["counts"]["gone"],"history")
    for step,arch in a["points"].items():
        panel0=read(oldfile(root/step/"dev/rides.json"))
        dev={"archive":panel(panel0,arch["dev"])}
        weights={"archive":frozen(filesame(oldfile(root/step/"weights.pt"),arch["weights"]))["state"]}
        desc={"archive":dict(dev=arch["dev"],weights=arch["weights"],rides=digest(root/step/"dev/rides.json"),net=fingerprint(dict(weights["archive"])),
             updates=arch["updates"],**(dict(commands=arch["commands"],groups=arch["groups"],prefix=arch["prefix"]) if online else dict(mean_loss=read(oldfile(root/step/"summary.json"))["mean_loss"])))}
        for arm,home in arms.items():
            if step not in data[arm]["points"]:continue
            val=data[arm]["points"][step]
            folder=K/"frozen"/home.name/step
            dev[arm]=panel(read(filesame(folder/"dev/rides.json",val["rides"])),val["dev"])
            weights[arm]=frozen(filesame(folder/"weights.pt",val["weights"]))["state"]
            desc[arm]=dict(dev=val["dev"],weights=val["weights"],rides=val["rides"],net=fingerprint(dict(weights[arm])),
                 **(dict(**val["end"],prefix=val["prefix"]) if online else dict(updates=int(step),mean_loss=val["train_loss"],draws=val["draws"])))
        delta={}
        for x,y in cases:
            if x not in desc or y not in desc:continue
            cp=dict(paired=difference(dev[x],dev[y]),net=net_stats(weights[x],weights[y]))
            if online:cp["streams"]=streamdiff(tapes[x][:desc[x]["groups"]],tapes[y][:desc[y]["groups"]])
            elif x!="archive":
                def values(arm):
                    return np.frombuffer(b"".join((arms[arm]/k/"draws.bin").read_bytes() for k in a["points"] if int(k)<=int(step)),dtype="<i8").reshape(-1,96)
                l,r=values(x),values(y)
                cp["equal_indices"]=[int(np.sum(l[:,u:v]==r[:,u:v])) for u,v in [(0,48),(48,72),(72,96)]]
            delta[x+"_"+y]=cp
        comparison[step]=dict(budget=int(step),runs=desc,delta=delta)
    if tag in selected:
        z=comparison[str(main)]["delta"]["old_new"]
        indicators.update(teacher_changed=reg["old"]["parents"]!=reg["new"]["parents"],rows_changed=reg["old"]["rows"]!=reg["new"]["rows"],
             sampler_changed=reg["old"]["sampler"]!=reg["new"]["sampler"],weights_changed=not z["net"]["same"],
             tasks_changed=not z["streams"]["tasks"]["same"],commands_changed=not z["streams"]["actions"]["same"])
    expected={"old","new"} if tag in selected else set(ARMS)
    out=dict(tag=tag,threshold=main,inputs=indicators,arms=sorted(arms),results=comparison,
        registers={k:read(p/"closed.json")["registration"] for k,p in arms.items()},original=name(root),code=digest(Path(__file__)))
    if set(arms)==expected:bind(OUT/(tag+".json"),out)
    step=comparison[str(main)]
    print(tag,"dev",{k:v["dev"] for k,v in step["runs"].items()},"old_new" if "old_new" in step["delta"] else "archive_hist",
       [(len(v["paired"]["gained"]),len(v["paired"]["lost"]),v["net"]["different"]) for v in step["delta"].values()][-1],flush=True)

def decisions(stage):
    d={}
    full={}
    for arm in ARMS:
        root=K/stage/arm
        m=read(root/"result.json")
        check(not m["fail"] and m["plan"]==digest(root/"registration.json"),"Sampling")
        labels={}
        results={}
        ids=set()
        for tid,h in m["files"].items():
            f=filesame(root/"tasks"/(tid+".json"),h)
            v=read(f)
            with np.load(filesame(f.with_suffix(".npz"),v["sha"]),allow_pickle=False) as z:
                for j,t in enumerate(v["tags"]):
                    if t["kind"]!="decision":continue
                    public=sha(b"".join(z[k][j].tobytes() for k in ("packed_grid","geometry","local")))
                    check((tid,public) not in labels,"unique")
                    labels[(tid,public)]=t["cmd"]
                    ids.add(tid)
            results[tid]={k:dict(greedy=v["base"][k]["greedy"]["commands"],
                sampled=[t["commands"] for t in v["base"][k].get("sampled",[])])for k in ("old","new")}
        d[arm]=dict(bank=digest(root/"result.json"),stats=m["stats"],counts=m["counts"],unique=len(ids),decisions=len(labels),
                label_hash=sha(pack(sorted((a,b,c) for (a,b),c in labels.items()))))
        full[arm]=(labels,results,m["labels"])
    delta={}
    for x,y in (("hist","old"),("hist","new"),("old","new")):
        a,r,j=full[x]
        b,t,h=full[y]
        rows={}
        for k in ("old","new"):
            joined=set(r)&set(t)
            good=lambda z:{n for n in joined if z[k][n]["greedy"]}
            rows[k]=dict(same=sum(r[n][k]["greedy"]==t[n][k]["greedy"] for n in joined),
                   same_sampled=sum(sum(u==v for u,v in zip(r[n][k]["sampled"],t[n][k]["sampled"])) for n in joined),
                   changed_kind=sum(j[k][n]["kind"]!=h[k][n]["kind"] for n in joined),gained=sorted(good(h)-good(j)),lost=sorted(good(j)-good(h)))
        shared=a.keys()&b.keys()
        delta[x+"_"+y]=dict(shared_public=len(shared),same_moves=sum(a[k]==b[k] for k in shared),
              different_moves=sum(a[k]!=b[k] for k in shared),lost=len(a)-len(shared),gained=len(b)-len(shared),teachers=rows)
    bind(OUT/(stage+".json"),dict(stage=stage,arms=d,delta=delta,code=digest(Path(__file__))))
    print(stage,{k:v["decisions"] for k,v in d.items()},delta["old_new"]["shared_public"],delta["old_new"]["same_moves"],flush=True)

if __name__=="__main__":
    setup()
    for tag in sys.argv[1:]:
        if tag in ("first","second"):decisions(tag)
        else:compare(tag)
