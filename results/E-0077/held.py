"""Common-input held-T01 diagnostic for physical first moves to one public address."""
from collections import Counter
from functools import lru_cache
import multiprocessing
import traceback
import native
from native import BANKS,HERE,RUNS,bank,environment,log,save,sha,split_bins
from policy_impl import BlindView,Head,MOVES,Policy,grid,np,torch
from maze.environment import Status
from maze.grid import destination,wave

def worker(name):
    row=native.ROWS[name]
    torch.manual_seed(7701);actor=Policy(Head(),"U",native.BASELINE)
    env=environment(row);w=len(env.level.grid[0]);events=[];moves=[]
    @lru_cache(maxsize=32)
    def truth(t):
        return {p:d for p,d,_ in wave(env.level.grid,[(t%w,t//w)])}
    while env.status==Status.RUNNING:
        v=BlindView.observe(env.view)
        a=actor(v)
        if env.steps in (0,4,12,24,40,64):
            p,g,t,k=actor.target(v)
            _,_,allowed,_=actor.encode(v)
            pair,l,c,j=grid(v.memory,g).proposals(p,t)
            flat,ll,cf,jf=grid(v.memory,g,True).proposals(p,t)
            assert l==ll
            d=truth(t);distance=d.get(v.position)
            correct=[i for i,m in enumerate(MOVES) if distance and d.get(destination(env.level.grid,v.position,m))==distance-1]
            def indices(z):return np.flatnonzero(z).tolist()
            events.append(dict(step=env.steps,p=p,goal=g,t=t,kind=k,l=l,cost=c,flat_cost=cf,medians=j,flat_medians=jf,
                memory=v.memory,sensors=[v.fuel_distance,v.repair_distance],incoming=None if v.last_move is None else v.last_move.name,
                moved=v.moved,rank=indices(allowed),true_steps=distance,correct=correct,issued=MOVES.index(a),
                I=indices(pair[0]),S=indices(pair[1]),FI=indices(flat[0]),FS=indices(flat[1])))
        moves.append(str(MOVES.index(a)));env.step(a)
    return dict(name=name,family=row["family"],moves="".join(moves),steps=env.steps,status=env.status.name,
                refuels=env.refuels,repairs=env.repairs,events=events)

def aggregate(rows):
    scores={k:[] for k in ("I","S","FI","FS")}; raw=Counter();reasons=Counter()
    changed_mass=[];maps_changed=[];predictors={}
    for r in rows:
        local={k:[] for k in scores};changes_here=[]
        for e in r["events"]:
            raw["views"]+=1
            if not e["correct"]:
                reasons["P_equals_T" if e["p"]==e["t"] else "no_true_path"]+=1;continue
            correct=set(e["correct"]);rank=set(e["rank"])
            raw["eligible"]+=1;raw["third"]+=int(e["l"] is not None)
            raw["joint_reachable"]+=int(e["cost"] is not None)
            raw["target_in_rank"]+=int(bool(rank&correct))
            for k in scores:
                mask=set(e[k])
                mass=len(mask&correct)/max(1,len(mask))
                local[k].append(mass)
                raw[k+"_size"]+=len(mask)
                raw[k+"_any_correct"]+=bool(mask&correct)
                raw[k+"_kept"]+=bool(mask&rank)
                raw[k+"_empty"]+=not mask
            if e["S"]!=e["I"]:
                raw["changed"]+=1
                changes_here.append(local["S"][-1]-local["I"][-1])
        if changes_here:
            maps_changed.append(r["name"]);changed_mass.extend(changes_here)
        if local["I"]:
            rowmeans={k:float(np.mean(z)) for k,z in local.items()}
            predictors[r["name"]]=rowmeans
            for k in scores:scores[k].append(rowmeans[k])
    return dict(maps=len(rows),eligible_maps=len(scores["I"]),changed_maps=maps_changed,
        mass={k:float(np.mean(v)) if v else None for k,v in scores.items()},
        changed_view_delta=float(np.mean(changed_mass)) if changed_mass else None,raw=raw,exclusions=reasons,per_map=predictors)

def main():
    out=RUNS/"LS01H";out.mkdir(exist_ok=False)
    try:
        rows=bank("train");names=[str(n) for b in split_bins(rows) for n in b[:16]]
        assert len(set(names))==160 and not set(names)&{n for block in native.schedule(rows) for n,_ in block}
        save(out/"inputs.json",dict(names=names,T01=BANKS["train"][1],seed=7702,steps=[0,4,12,24,40,64]))
        cases=[]
        with multiprocessing.get_context("spawn").Pool(2,initializer=native.setup,initargs=("train",)) as pool:
            for r in pool.imap(worker,names):
                log(out/"episodes.jsonl",r);cases.append(r)
        result=aggregate(cases)
        per={f:aggregate([r for r in cases if r["family"]==f]) for f in sorted({r["family"] for r in cases})}
        for v in per.values():v.pop("per_map",None)
        save(out/"summary.json",dict(**result,families=per,episodes=sha(out/"episodes.jsonl")))
        print("LS01H",result["mass"],len(result["changed_maps"]),result["raw"],flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()
