"""Static audit. No rollout, training, or inferred causal gradients."""
from collections import Counter,defaultdict
import hashlib,json
from pathlib import Path
from core108 import I,D,F,H,G,read,sha,digest,pinned,check,bind,engine,name,pack

V=F/"review-20261216"
M=read(pinned(V/"lineage.json"))["weights"]
def nested(x,field):
    for k in field.split("."):x=x[k]
    return x

def parents():
    origins={}
    for key,v in M.items():
        if key.startswith("B0") or key in ("B10","B11"):continue
        p=D/v["path"]
        check(digest(p)==v["sha256"],key)
        if key!="B12":
            reg=D/v["reference"]
            check(digest(reg)==v["reference_sha"] and nested(read(reg),v["field"])==M[v["parent"]]["sha256"],key)
        if key in ("B12","R28","R34","S38","R39","R45","R46","R47","D100","D50"):
            origins[digest(p)]=dict(donor=key,file=name(p),anchor=key)
    for alias,actor,prep,base in [
        ("leaves41","runs/grpo-g4-leaves-4-s95002-elite-transfer/1024","leaf-departures/n4/models/warm/2048","R39"),
        ("public46","runs/grpo-g4-memory46-public-32-s95002-elite-transfer/1024","memory46-training/public/32","R46"),
        ("joint47","runs/grpo-g4-azimuth46-joint-16-s95002-elite-transfer/1024","azimuth46/joint/16","R46"),
        ("rescue48",None,"credit47/rescuehigh/128","R47")]:
        orig=F/prep.split("/")[0]/"registration.json"
        check(read(orig)["weights"]==M[base]["sha256"],alias)
        dest=F/(actor or prep)
        p=F/prep/"weights.pt"
        if actor:
            cfg=read(dest/"config.json")
            check(cfg["initial"]==cfg["config"]["source_weights"]==digest(p) and
                read(dest/"summary.json")["weights"]==digest(dest/"weights.pt"),alias)
        origins[digest(dest/"weights.pt")]=dict(donor=alias,anchor=base,file=name(dest/"weights.pt"),
            prep=name(p),prep_sha=digest(p),registration=name(orig),registration_sha=digest(orig))
    p=F/"baselines/scratch-95002/weights.pt"
    origins[digest(p)]=dict(donor="scratch",file=name(p),anchor="scratch")
    for v in origins.values():
        a=v["anchor"]
        v["line"]=[a]
        while a not in ("B12","scratch","R28","R34"):
            a=M[a]["parent"]
            v["line"].append(a)
        v["class"]="direct" if v["donor"] in ("R28","R34") else "descendant" if a in ("R28","R34") else "other_start"
    return origins

def scan():
    e=engine(False)
    old={x["task_id"]:x for pool in read(F/"achieved-goals/train.json").values() for x in pool}
    fresh=read(G/"material/confirmed/groups-relabeled.json")
    new={x["task_id"]:x for pool in fresh["bank"].values() for x in pool}
    lost=set(old)-set(new)
    bank=digest(F/"achieved-goals/train.json")
    data=read(pinned(H/"actual.json"))
    check(len(lost)==data["gone"] and len(old)==data["source_count"] and
        all(all(old[t][k]==new[t][k] for k in ("grid","fuel","health")) for t in old.keys()&new.keys()),"Bank")
    orig=parents()
    cases={}
    idx={}
    stats=Counter()
    donors=Counter()
    methods=defaultdict(Counter)
    totals=defaultdict(Counter)
    outcomes=Counter()
    for key,entry in data["detail"].items():
        folder=F/"runs"/key
        marks={}
        initials=set()
        budgets={}
        for b,z in entry["budgets"].items():
            f=folder/b
            cfg=read(f/"config.json")
            s=read(f/"summary.json")
            check(digest(f/"summary.json")==z["summary"] and s["config"]==cfg["config"] and
                cfg["config"]["achieved_bank"]==bank and s["groups"]==z["groups"] and
                cfg["method_implementation"]==digest(F/"objectives.py"),key)
            initials.add(cfg["initial"])
            marks.setdefault(s["groups"],[]).append((b,z,s))
            budgets[b]=dict(groups=s["groups"],commands=s["commands"],updates=s["updates"],prefix=z["prefix"],
                 category=z["category"],config=digest(f/"config.json"),weights=s["weights"])
        check(len(initials)==1,key)
        donor=initials.pop()
        method=cfg["config"]["method"]
        hist={}
        hasher=hashlib.sha256()
        seen=Counter()
        items=[]
        with (folder/"groups.jsonl").open("rb") as stream:
            for i in range(1,max(marks)+1):
                line=stream.readline()
                hasher.update(line)
                g=json.loads(line)
                tid=g["task"]
                check(g["group"]==i and g["accepted"]==e.obj.accepted(method,g["rides"]),key)
                if tid in old:
                    seen["goal_groups"]+=1
                    check(all(x["name"]==old[tid]["name"] for x in g["rides"]),key)
                    if tid in lost:
                        seen["missing_groups"]+=1
                        seen["missing_accepted"]+=int(g["accepted"])
                        rec=dict(group=i,row_sha=sha(line),commands=g["commands"],task=tid,kind=g["kind"],updates=g["updates"],
                            accepted=g["accepted"],varying=g["varying"],loss_logged=g["mean_loss"] is not None,
                            max_grad_logged=g["max_grad"],wins=g["wins"],width=len(g["rides"]))
                        if g["accepted"]:
                            adv=e.obj.advantages([r["actual_return"] for r in g["rides"]],method,tid,hist)
                            rec["all_zero_advantages"]=all(a==0. for a in adv)
                            for c in [methods[method],totals[orig[donor]["class"]]]:
                                c.update(accepted=1,flat_rewards=int(not rec["varying"]),zero_adv=int(rec["all_zero_advantages"]),
                                    with_loss=int(rec["loss_logged"]),reported_zero_norm_with_loss=int(rec["loss_logged"] and not rec["max_grad_logged"]))
                        items.append(rec)
                for b,z,s in marks.get(i,[]):
                    check(dict(+seen)==dict(+Counter(z["counts"])) and z["prefix"]==hasher.hexdigest()
                        and s["commands"]==g["commands"] and s["updates"]==g["updates"],key+" "+b)
        stats.update(seen)
        outcomes[entry["category"]]+=1
        check(entry["category"]=="missing_accepted" if seen["missing_accepted"] else entry["category"]!="missing_accepted",key)
        if seen["missing_accepted"]:
            o=orig[donor]
            if o["donor"]=="scratch":check(cfg["config"]["origin"] in ("scratch","early-scratch-control","scratch-flat-skip") and cfg["config"]["seed"]==95002,"Scratch")
            donors[o["donor"]]+=1
            totals[o["class"]].update(branches=1,missing_groups=seen["missing_groups"])
            cases[key]=dict(category=entry["category"],initial=donor,method=method,donor=o["donor"],kind=o["class"],budgets=budgets,
                            first_accepted=next(x["group"] for x in items if x["accepted"]),items=items)
        elif items:idx[key]=dict(budgets=budgets,items=items)
    check(dict(stats)==data["groups"] and outcomes==data["branches"] and len(cases)==214,"Counts")
    main_starts={Path(v["path"]).parts[3] for v in M.values() if "/runs/" in v["path"]}
    bound=set(cases)&main_starts
    print("groups",stats,"cohorts",dict(totals),"names",donors,"endpoints",bound,flush=True)
    return dict(script=digest(Path(__file__)),actual=digest(H/"actual.json"),old=bank,new=digest(G/"material/confirmed/groups-relabeled.json"),
         registration=digest(F/"objectives.py"),groups=stats,branch_counts=outcomes,counts=totals,methods=methods,
         endpoints=sorted(bound),donors=donors,origins=orig,branches=cases,rejected_only=idx,
         scope="Historical accepted groups. Zero advantages recalculated by method, with DCPO history for the same task. Neither acceptance nor a logged batch norm proves a nonzero per-group gradient. other_start applies only to initial weights.")
if __name__=="__main__":bind(I/"impact.json",scan())
