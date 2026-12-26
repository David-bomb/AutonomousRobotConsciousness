"""Пересчитать первый ход на train и сверить записи dev и этапов без заездов."""
from pathlib import Path
import sys
import torch

from protocol import HERE,read,digest,course
from service_radial47 import policy

PHASES={182:"firstgreedy48",191:"wakefirst48",193:"first100",196:"first50"}


def inputs(n):
    if n==182:
        from service_start48_training import load
        g=load()
    elif n==191:
        from service_wakefirst48 import data
        z=data("cpu")
        return z["x"],z["a"],z["r"],1
    else:
        from service_start49_training import load
        g=load({193:"minus100",196:"minus50"}[n])
    return g["head"],g["action"],g["rewards"],4


def choices(x,a,r,m,net):
    new=net.head(x).argmax(1)
    idx=torch.arange(len(x))
    used=(idx//m)%5!=0
    before=r[idx,a]
    after=r[idx,new]
    assert (x[:,623]==1).all() and len(x)==960*m and (before>=0).all()
    results={}
    for mode,keep in (("native",idx%m==0),("four",idx>=0)):
        if m==1 and mode=="four":break
        for part,selection in (("fit",used),("unused",~used)):
            active=keep&selection
            old=before[active]>0
            ok=after[active]>0
            results[mode+"-"+part]=dict(count=int(active.sum()),wins=int(ok.sum()),
                total=float(after[active].double().sum()),changed=int((new[active]!=a[active]).sum()),
                lost=int((old&~ok).sum()),gained=int((~old&ok).sum()))
    return results


def rides(folder,split):
    items=read(folder/split/"rides.json")
    out={p["name"]:p for p in items}
    assert len(items)==len(out)==100
    return out


def evaluate(rows,prior,cache):
    assert set(rows)==set(prior)
    same=won=lost=gained=seen=first_lost=first_won=0
    for name,p in rows.items():
        cmd=p["commands"]
        ref=prior[name]
        assert len(cmd)==p["steps"] and len(cmd)>0
        key=name,cmd[0]
        record=(cmd,p["status"],p["actual_return"],p["services"],p["bumps"],p["qualified"])
        if key in cache:
            seen+=1
            assert cache[key]==record,(name,cmd[0])
        else:cache[key]=record
        good=p["success"]
        won+=good
        lost+=ref["success"] and not good
        gained+=good and not ref["success"]
        same+=cmd[0]==ref["commands"][0]
        if cmd[0]!=ref["commands"][0]:
            first_lost+=ref["success"]
            first_won+=good
    assert gained-lost==first_won-first_lost
    return dict(wins=won,changed=100-same,gained=gained,lost=lost,matched=seen)


def changed_weights(baseline,net):
    state=net.state_dict()
    assert set(state)==set(baseline)
    key="head.0.weight"
    assert all(torch.equal(v,baseline[k])for k,v in state.items()if k!=key)
    changed=state[key]!=baseline[key]
    assert changed.shape==(128,627)
    count=int(changed.sum())
    assert int(changed[:,623].sum())==count
    return count


@torch.inference_mode()
def main(n,online):
    torch.set_num_threads(1)
    folder=HERE/PHASES[n]
    reg=digest(folder/"registration.json")
    assert read(folder/"check.json")["registration"]==reg
    ctl=folder/"direct/0"
    x,a,r,m=inputs(n)
    base=policy(ctl/"weights.pt","cpu")
    assert torch.equal(base.head(x).argmax(1),a)
    state=base.state_dict()
    plan=read(folder/"nominations.json")
    runs=[(folder/p["arm"]/"0",p,False)for p in plan["points"]]
    if online:
        c=read(folder/"complete.json")
        assert c["registration"]==reg
        for p in c["outcomes"]+c["repeat"]:
            assert p["origin"]in plan["nominees"]
            key=f'grpo-g4-{p["origin"]}-s{p["seed"]}-elite-transfer'
            runs.append((HERE/"runs"/key/str(p["budget"]),p,True))
    prior={s:rides(ctl,s)for s in ("stage","dev")}
    cache={s:{}for s in prior}
    out={}
    for path,p,is_rl in runs:
        assert digest(path/"weights.pt")==p["weights"]==read(path/"summary.json")["weights"]
        net=policy(path/"weights.pt","cpu")
        count=changed_weights(state,net)
        train=choices(x,a,r,m,net)
        if not is_rl:
            assert count==len(p["details"])
            assert set(p["train"])==set(train)
            for key,rec in train.items():
                avg,wins,neg_loss,neg_count=p["train"][key]
                assert [wins,neg_loss,neg_count]==[rec["wins"],-rec["lost"],-rec["changed"]]
                assert abs(avg-rec["total"])<1.e-5
        else:assert count==p["first_weights_changed"]
        rec=dict(changed_weights=count,train=train,online=is_rl,weights=p["weights"])
        for s in cache:
            rec[s]=evaluate(rides(path,s),prior[s],cache[s])
        assert rec["dev"]["wins"]==p["dev"] and sum(v["qualified"] for v in rides(path,"stage").values())==p["stage"]
        name=path.relative_to(HERE).as_posix()
        assert name not in out
        out[name]=rec
    totals={s:sum(p[s]["matched"]for p in out.values())for s in cache}
    assert all(totals[s]+len(cache[s])==100*len(out)for s in totals)
    result=dict(driver=digest(Path(__file__)),phase=n,registration=reg,preparation=digest(folder/"nominations.json"),
                complete=digest(folder/"complete.json")if online else None,matched=totals,points=out)
    dest=HERE/"initial-consistency"/str(n)/("online.json"if online else "preparation.json")
    course.register(dest,result)
    print(n,len(out),totals,"weights and matched continuations agree",flush=True)


if __name__=="__main__":
    assert len(sys.argv)==3 and sys.argv[2]in ("preparation","online")
    main(int(sys.argv[1]),sys.argv[2]=="online")
