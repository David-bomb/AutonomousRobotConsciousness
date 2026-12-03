"""Independent native replay of the final E59 or E60 checkpoint, limited to E18-dev."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path("C:/Users/David/University/Diplom")
DEV=ROOT/"results/E-0018/data/dev.jsonl"
DEV_HASH="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_bytes())
def lines(p):
    return list(map(json.loads,p.read_bytes().splitlines()))
def indexed(p):
    data=lines(p)
    answer={r["name"]:r for r in data}
    assert len(data)==len(answer)==100,p
    return answer
def save(p,obj):
    with p.open("x",encoding="utf-8") as file:
        json.dump(obj,file,indent=2)
def selection(exp,phase):
    runs=exp/"runs"
    if phase=="FF-V":
        result=load(runs/"FF-F/result.json")["ppo"]
        weights=runs/"FF-RT/frozen.pt"
        ref=runs/"FF-F/ppo.jsonl"
        assert sha(weights)==result["weights_sha"]==load(runs/"FF-RT/result.json")["sha"]
        assert sha(ref)==result["episodes_sha"]
        return weights,ref,"last-20",[(runs/"FF-F/inputs.json","sources")]
    assert len(lines(runs/"M05/scores.jsonl"))==3
    candidates=[]
    for u in (8,16,32):
        rr=indexed(runs/"M05"/f"rl-{u:02}.jsonl").values()
        wins=[r for r in rr if r["status"]=="SUCCESS"]
        candidates.append((-len(wins),sum(r["steps"] for r in wins),u))
    u=min(candidates)[2]
    selected=load(runs/"M05/selection.json")
    weights=runs/"M05/frozen.pt";ref=runs/"M05"/f"rl-{u:02}.jsonl"
    assert selected["update"]==u and selected["sha"]==sha(weights)==sha(runs/"M04t"/f"rl-{u:02}.pt")
    return weights,ref,f"rl-{u:02}",[(runs/"M05/inputs.json","code")]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["M06","FF-V"])
    parser.add_argument("--out",type=Path)
    args=parser.parse_args();phase=args.phase
    exp=ROOT/"results"/("E-0059" if phase=="M06" else "E-0060")
    weights,ref,tag,pinned=selection(exp,phase)
    assert sha(DEV)==DEV_HASH
    maps=indexed(DEV);author=indexed(ref)
    assert maps.keys()==author.keys()
    for path,key in pinned:
        for name,expected in load(path)[key].items():
            assert Path(name).name==name and sha(exp/name)==expected,(name,expected)
    runtime=set()
    def watch(event,args):
        if event not in {"open","ctypes.dlopen"} or not args or not isinstance(args[0],str):return
        p=Path(args[0])
        if not p.is_absolute() or not p.is_relative_to(ROOT) or p.is_relative_to(ROOT/"venv"):return
        if p.suffix.lower()==".pyc":
            try:p=Path(importlib.util.source_from_cache(str(p)))
            except ValueError:return
        if p.suffix.lower() in {".dll",".py",".pt",".pyd"}:runtime.add(p)
    sys.addaudithook(watch)
    sys.path[:0]=[str(exp),str(ROOT/"results/E-0018"),str(ROOT)]
    import torch
    from maze.levels import Level
    from maze.environment import Environment, Status
    from policy import BlindView, MOVES
    entry="policy_impl" if (exp/"policy_impl.py").exists() else "metric"
    module=importlib.import_module(entry)
    assert Path(module.__file__).resolve()==(exp/(entry+".py")).resolve()
    torch.manual_seed(0);torch.set_num_threads(1)
    out=args.out or exp/"evaluation"/phase
    out.mkdir(parents=True,exist_ok=True)
    stats=Counter();families=Counter();faults=[];commands=0
    with torch.inference_mode(),(out/"episodes.jsonl").open("x",encoding="utf-8") as file:
        for name,r in maps.items():
            env=Environment(Level.parse("\n".join([name,f"{r['fuel']} {r['health']}",*r["grid"]])))
            actor=module.load_policy(weights);seq=[];changed=0;first=None
            if phase=="FF-V":
                base=lru_cache(maxsize=256)(module.features.guard.GuardedPolicy(module.features.frozen()[0]))
            while env.status is Status.RUNNING:
                v=BlindView.observe(env.view);move=actor(v)
                if phase=="FF-V" and move!=base(v):
                    if first is None:first=env.steps
                    changed+=1
                seq.append(str(MOVES.index(move)));env.step(move)
            win=int(env.status is Status.SUCCESS)
            row=dict(name=name,family=r["family"],status=env.status.name,success=win,steps=env.steps,
                     moves="".join(seq),refuels=env.refuels,repairs=env.repairs)
            if phase=="M06":row["reward"]=win-.001*min(env.steps,150)
            else:row.update(changes=changed,first_change=first)
            diff=[f for f in set(row)|set(author[name]) if f not in row or f not in author[name] or row[f]!=author[name][f]]
            if diff:faults.append(dict(name=name,fields=sorted(diff)))
            file.write(json.dumps(row)+"\n");file.flush();commands+=env.steps;stats[row["status"]]+=1;families[r["family"]]+=win
    files=sorted(runtime.copy())
    save(out/"verification.json",dict(phase=phase,selected=tag,n=len(maps),success=stats["SUCCESS"],steps=commands,
        terminals=stats,by_family=families,mismatches=faults,raw=sha(out/"episodes.jsonl")))
    save(out/"manifest.json",dict(dev=DEV_HASH,weights=sha(weights),reference=sha(ref),weights_path=str(weights),
        reference_path=str(ref),stage_pins={str(p):sha(p) for p,k in pinned},runtime={str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()},
        entry=entry+".load_policy",torch=str(torch.__version__),driver=sha(Path(__file__))))
    print(phase,tag,stats["SUCCESS"],commands,len(faults))
    return int(bool(faults))
if __name__=="__main__":
    raise SystemExit(main())
