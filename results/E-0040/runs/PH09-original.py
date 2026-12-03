"""PH09 records the physical planner's selected address separately from nearest-service labels."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import multiprocessing
import time
import traceback
from run import (DATA,HERE,BlindView,Environment,MOVES,Policy,append,bank,cached,destination,entries,
                 get_split,init_worker,load,locations,np,result,save,sha,torch,wave)


def collect_map(job):
    case,archive,idx=job
    _,_,lvl=case
    env=Environment(lvl)
    net=cached("before.pt")
    policy=Policy(net)
    places={r["step"]:r for r in idx}
    encoded=[]; diag=[]
    nearest=[{p:d for p,d,_ in wave(lvl.grid,locations(lvl.grid,s))} for s in "FR"]
    @lru_cache(maxsize=None)
    def field(point):
        return {p:d for p,d,_ in wave(lvl.grid,[point])}
    for step,action in enumerate(archive["moves"]):
        if step in places:
            v=BlindView.observe(env.view)
            assert tuple(places[step]["position"])==v.position
            z,meta=policy.inputs(v)
            with torch.no_grad():
                f,b,sites=policy.guard.route.encode(v)
                logits=torch.from_numpy(b)+net.legacy.planner.adjust(torch.from_numpy(f)).squeeze(-1)
                a,k=np.unravel_index(logits.argmax().item(),logits.shape)
                point=int(sites[a,k])
                w=len(v.memory[0])
                p=(point%w,point//w)
                sym=lvl.grid[p[1]][p[0]]
                assert sym in "BFR" or p==lvl.goal
                k="BFR".index(sym) if p!=lvl.goal else 0
                d=field(p); start=d.get(v.position)
                reading=(None,v.fuel_distance,v.repair_distance)[k]
                tm=np.zeros(8,bool); sm=np.zeros(8,bool)
                for j,move in enumerate(MOVES):
                    dest=destination(lvl.grid,v.position,move)
                    if dest is not None:
                        tm[j]=start is not None and d.get(dest)==start-1
                        sm[j]=reading is not None and nearest[k-1].get(dest)==reading-1
                encoded.append((*z,tm,sm))
                diag.append(dict(name=lvl.title,bank=case[0],step=step,position=v.position,point=p,
                     service="BFR"[k],actual=start,reading=reading,gate=int(z[3]),base=int(action),
                     feasible_actions=int((z[1]>-999).sum()),joint=bool(meta[10] or meta[9])))
        env.step(MOVES[int(action)])
    now=result(case,env,map(int,archive["moves"]))
    assert all(now[k]==archive[k] for k in ("name","moves","status","steps","refuels","repairs"))
    return now,diag,tuple(np.asarray(v) for v in zip(*encoded))


def collect():
    split=get_split()
    archives={r["name"]:r for r in entries(DATA/"PH01-trips.jsonl") if r["group"]=="diagnostic"}
    index={}
    for r in entries(DATA/"PH01-index.jsonl"):
        if r["group"]=="diagnostic":
            index.setdefault(r["name"],[]).append(r)
    for k in ("T00","T01"):
        cases=bank(k)
        jobs=[(cases[n],archives[n],index[n]) for n in split[k]["diagnostic"]]
        parts=[]
        with multiprocessing.get_context("spawn").Pool(2,initializer=init_worker) as pool:
            for now,diag,values in pool.imap(collect_map,jobs):
                append("PH09-trips.jsonl",now)
                for r in diag:
                    append("PH09-index.jsonl",r)
                parts.append(values)
        filename=DATA/f"PH09-{k}.npz"
        merged=[np.concatenate(v) for v in zip(*parts)]
        np.savez_compressed(filename,**dict(zip(("geom","base","feature","kind","target_mask","service_mask"),merged)))
        append("PH09-shards.jsonl",dict(bank=k,count=len(merged[0]),sha256=sha(filename)))


@torch.no_grad()
def analyze():
    names=(("G05","before.pt",False),("PH02","supervised.pt",False),("RL","frozen.pt",False),("PH05","frozen.pt",True))
    models=[(name,load(f),ablate) for name,f,ablate in names]
    all_idx=entries(DATA/"PH09-index.jsonl")
    out={}
    for shard in entries(DATA/"PH09-shards.jsonl"):
        k=shard["bank"]; path=DATA/f"PH09-{k}.npz"
        assert sha(path)==shard["sha256"]
        rows=[r for r in all_idx if r["bank"]==k]
        with np.load(path) as vals:
            z=tuple(torch.from_numpy(vals[n]) for n in ("geom","base","feature","kind"))
            tm,sm=vals["target_mask"],vals["service_mask"]
        preds={}
        for name,net,ablate in models:
            preds[name]=np.concatenate([net(*(v[i:i+128] for v in z),ablate=ablate).argmax(-1).numpy()
                                         for i in range(0,len(rows),128)])
        # Exact G05 is evaluated one view at a time during collection. Allow any very rare
        # batch-rounding ties but record them separately from physical comparisons.
        original=np.array([r["base"] for r in rows])
        rounding=int((original!=preds["G05"]).sum())
        preds["G05"]=original
        groups=np.array(["B" if r["service"]=="B" else "ineligible" if r["gate"]<0 else
                         "eligible_nearest" if r["actual"]==r["reading"] else "eligible_farther" for r in rows])
        summary={}
        examples=[]
        for b,a in (("G05","PH02"),("PH02","RL"),("PH05","RL")):
            per={}
            old,new=preds[b],preds[a]
            ix=np.arange(len(rows))
            tx,ty=tm[ix,old],tm[ix,new]
            sx,sy=sm[ix,old],sm[ix,new]
            for label in np.unique(groups):
                m=groups==label
                per[label]=dict(n=int(m.sum()),changed=int((m&(new!=old)).sum()),
                    correct_before=int((m&tx).sum()),correct_after=int((m&ty).sum()),
                    improved_target=int((m&~tx&ty).sum()),harmed_target=int((m&tx&~ty).sum()),
                    service_better_target_worse=int((m&~sx&sy&tx&~ty).sum()),
                    target_better_service_worse=int((m&sx&~sy&~tx&ty).sum()))
            summary[b+" -> "+a]=per
            for i in np.flatnonzero((old!=new)&(tx!=ty))[:5]:
                examples.append(dict(contrast=[b,a],**rows[i],old=int(old[i]),new=int(new[i]),
                              target=tm[i].nonzero()[0].tolist(),nearest=sm[i].nonzero()[0].tolist()))
        out[k]=dict(comparisons=summary,batch_rounding_disagreements=rounding,examples=examples)
    save("PH09-comparison.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("collect","analyze"))
    phase=parser.parse_args().phase
    torch.set_num_threads(1)
    with (DATA/f"PH09-{phase}-started.json").open("x",encoding="utf-8") as file:
        json.dump(dict(start=time.time(),protocol=sha(HERE/"protocol-transfer.md"),source=sha(HERE/"transfer.py")),file)
    try:
        (collect if phase=="collect" else analyze)()
        save(f"PH09-{phase}-complete.json",dict(end=time.time()))
    except BaseException:
        save(f"PH09-{phase}-failed.json",dict(traceback=traceback.format_exc()))
        raise
