"""Fresh physical W4 fitting and evaluation, using only the independent runtime and input maps."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from itertools import islice
import argparse
import json
import os
import sys
import time

HERE=Path(__file__).resolve().parent
ALL_NEW=os.environ.get("W4_ALL_NEW")=="1"
CLEAN=HERE/("rebuilt" if ALL_NEW else "clean")
STUDY=CLEAN/"results/RL90-2steps"
FUEL=STUDY/"fuelreturn"
OUTPUT=HERE/("retrained" if ALL_NEW else "computed")
FAMILIES=("direct","proof","surveys","combination","learned","ensemble")
def guard(event,args):
    if event not in ("open","ctypes.dlopen") or not isinstance(args[0],(str,bytes)):
        return
    p=Path(os.fsdecode(args[0])).resolve()
    if p.is_relative_to(HERE/"backup") or (ALL_NEW and (p.is_relative_to(HERE/"clean") or p.is_relative_to(HERE/"computed"))) or (p.is_relative_to(HERE.parents[1]) and not p.is_relative_to(HERE)) or p.is_relative_to(Path("C:/Users/David/University/Diplom/results")) or p.is_relative_to(Path("C:/Users/David/University/Diplom/maze")):
        raise RuntimeError("Historical evidence/runtime is inaccessible to this computation: "+str(p))
sys.addaudithook(guard)
for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[n]="1"
os.environ["DIPLOM_ROOT"]=str(CLEAN)
for n in ("RL90_POSTERIOR","RL90_COUPLED"):os.environ.pop(n,None)
sys.path.insert(0,str(FUEL))
def inputs():
    import torch
    import runtime
    torch.set_num_threads(1)
    assert runtime.ROOT==CLEAN
def gate():
    import fit_gate
    assert not any((FUEL/n).exists() for n in ("gate.pt","gate-data.npz","gate-train.json"))
    fit_gate.collect(1100,2900,"gate-data.npz")
    fit_gate.train("gate-data.npz","gate.pt")
def job(args):
    from branching import drive_reference
    row,opts,reference=args
    return drive_reference((row,opts,list(range(len(opts))),reference))
def save_json(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding="utf8")
def run_table(groups,split,stage,workers):
    from runtime import bank
    rows=bank(split);opts=[];idx={}
    for name,cfgs in groups.items():
        idx[name]=[]
        for conf in cfgs:
            if conf not in opts:opts.append(conf)
            idx[name].append(opts.index(conf))
    dest=OUTPUT/stage
    dest.mkdir(parents=True,exist_ok=True)
    done={}
    for p in dest.glob("*.json"):
        v=json.loads(p.read_bytes());done[v["name"]]=v
    started=time.perf_counter()
    refs={}
    if stage=="fit-nominated":
        # This bank was physically generated in this build's first fit pass. It only shares common
        # unmodified actions on identical trajectory prefixes. Older runs are outside the input guard.
        with (FUEL/"control-fit.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                rec=json.loads(line);refs[rec["geometry"]]=rec["results"][0]
        assert len(refs)==len(rows)
    with ProcessPoolExecutor(max_workers=workers,initializer=inputs) as pool:
        for rec in pool.map(job,[(r,opts,refs.get(r["geometry"])) for r in rows if r["name"] not in done]):
            name=rec["name"];p=dest/(name+".json");assert not p.exists()
            temp=p.with_suffix(".partial");temp.write_bytes(json.dumps(rec,separators=(",",":")).encode());temp.replace(p)
            done[name]=rec
            if len(done)%10==0:print(stage,len(done),round(time.perf_counter()-started,1),flush=True)
    for name,inds in idx.items():
        label=name+"-"+split
        records=[]
        for r in rows:
            rec=done[r["name"]]
            assert rec["geometry"]==r["geometry"]
            records.append(dict(name=r["name"],geometry=r["geometry"],results=[dict(rec["results"][j],index=i) for i,j in enumerate(inds)]))
        ledger=FUEL/(label+".jsonl")
        with ledger.open("w",encoding="utf8") as f:
            for rec in records:f.write(json.dumps(rec,separators=(",",":"))+"\n")
    summarize(groups,split)
def summarize(groups,split):
    """Apply the original terminal metrics and tie-break rule to the physical trips generated here."""
    import run
    saved=sys.argv[:]
    try:
        for name in groups:
            sys.argv=["run.py",name,split,"--workers","1","--unshared"]
            if name=="selection":sys.argv+=["--configs","pick-configs.json"]
            if name=="reported":sys.argv+=["--configs","reported-configs.json"]
            run.main()
    finally:
        sys.argv=saved
def fitting(workers):
    from fuel_policy import options
    groups={n:options(n) for n in FAMILIES};groups["control"]=[None]
    run_table(groups,"fit","fit-families",workers)
    import select_head
    select_head.propose()
def selecting(workers):
    import select_head
    summarize((*FAMILIES,"control"),"fit")
    select_head.propose()
    groups={"selection":json.loads((FUEL/"pick-configs.json").read_bytes())["candidates"],"control":[None]}
    run_table({"selection":groups["selection"]},"fit","fit-nominated",workers)
    run_table(groups,"pick","pick-nominated",workers)
    select_head.freeze()
    chosen=json.loads((FUEL/"weights.json").read_bytes())
    print("Fresh winning candidate",chosen,flush=True)
    plan=json.loads((HERE/"reference-plan.json").read_bytes())
    for key,name in (("freeze_sha256","freeze.json"),("weights_sha256","weights.json")):
        plan[key]=sha256((FUEL/name).read_bytes()).hexdigest()
    save_json(STUDY/"wave4-plan.json",plan)
    if ALL_NEW:
        # Parallel consumers can start from the selected weights before physical qualification is complete.
        spec=json.loads((HERE/"interface-template.json").read_bytes())
        spec["files"]={n:sha256((STUDY/"wave4"/n).resolve().read_bytes()).hexdigest() for n in spec["files"]}
        path=STUDY/"wave4/inference-before-qualification.json"
        path.write_bytes((json.dumps(spec,indent=2,sort_keys=True)+"\n").encode())
        print("Frozen policy before qualification",path,sha256(path.read_bytes()).hexdigest(),flush=True)
def trial_input(split):
    from runtime import bank
    if split in ("dev","A","B"):return bank(split)
    p,offset={"C":("E-0016/sequence/spatial/large.jsonl",9200),"D":("E-0016/sequence/spatial/large.jsonl",9300),
              "I":("ARC-dot/source/ARC-stress-100/maps.jsonl",0),"II":("E-0007/fresh.jsonl",0),"III":("E-0009/fresh.jsonl",0)}[split]
    with (CLEAN/"results"/p).open(encoding="utf8") as f:return list(map(json.loads,islice(f,offset,offset+100)))
def fresh_trip(task):
    import struct
    import math
    import zlib
    from runtime import env_for,MOVES,Status
    sys.path.insert(0,str(STUDY/"wave4"))
    import rl90_wave4
    split,row=task;sim=env_for(row)
    policy=rl90_wave4.load((FUEL/"weights.json").read_bytes());actions=bytearray();scores=sha256()
    vectors=bytearray() if ALL_NEW and split in ("dev","I","II","III") else None
    while sim.status is Status.RUNNING:
        q=list(map(float,policy.scores(sim.view)));assert len(q)==8 and all(math.isfinite(z) or z==float("-inf") for z in q)
        packed=struct.pack("<8d",*q);scores.update(packed)
        if vectors is not None:vectors.extend(packed)
        a=max(range(8),key=q.__getitem__);actions.append(a);sim.step(MOVES[a])
    if vectors is not None:
        score_dir=OUTPUT/"score-vectors";score_dir.mkdir(exist_ok=True)
        dst=score_dir/(split+"."+row["name"]+".zlib");tmp=dst.with_suffix(".partial")
        tmp.write_bytes(zlib.compress(vectors,3));tmp.replace(dst)
    return dict(split=split,name=row["name"],geometry=row["geometry"],initial=[row["fuel"],row["health"]],tier=row["tier"],actions=actions.hex(),
                scores_sha256=scores.hexdigest(),final=dict(outcome=sim.status.name,steps=sim.steps,refuels=sim.refuels,repairs=sim.repairs,
                final_position=list(sim.position),final=[sim.fuel,sim.health]))
def trials(splits,workers):
    folder=OUTPUT/"evaluation";folder.mkdir(exist_ok=True)
    tasks=[(s,r) for s in splits for r in trial_input(s)]
    with ProcessPoolExecutor(max_workers=workers,initializer=inputs) as pool:
        for rec in pool.map(fresh_trip,[(s,r) for s,r in tasks if not (folder/(s+"."+r["name"]+".json")).exists()]):
            p=folder/(rec["split"]+"."+rec["name"]+".json");temp=p.with_suffix(".partial");save_json(temp,rec);temp.replace(p)
    return {s:sum(json.loads((folder/(s+"."+r["name"]+".json")).read_bytes())["final"]["outcome"]=="SUCCESS" for r in trial_input(s)) for s in splits}
def official_control(workers,*,harvest=False):
    """Run the original complete evaluator on fresh starts, including its independent check of every step."""
    import gzip
    import struct
    import subprocess
    import zlib
    registration=STUDY/"wave4/seal.json"
    control=OUTPUT/"wave4-control"
    sealed=sha256(registration.read_bytes()).hexdigest()
    if not harvest:
        subprocess.run([sys.executable,"-X","utf8","-B",str(STUDY/"verify/evaluate.py"),"final","--seal",str(registration),
                        "--seal-sha256",sealed,"--output",str(control),"--workers",str(workers)],check=True)
    assert json.loads((control/"summary.json").read_bytes())["seal_sha256"]==sealed
    for record in json.loads((control/"episodes.json").read_bytes()):
        split=record["split"];name=record["id"];actions=bytearray();scores=bytearray()
        with gzip.open(control/split/(name+".jsonl.gz"),"rb") as stream:
            for line in stream:
                step=json.loads(line)
                if isinstance(step,list):
                    actions.append(step[10]);scores.extend(struct.pack("<8d",*(-float("inf") if v is None else v for v in step[9])))
        compact=dict(split=split,name=name,geometry=record["geometry"],initial=record["initial"],tier=record["tier"],
                     actions=actions.hex(),scores_sha256=sha256(scores).hexdigest(),final=record["final"])
        target=OUTPUT/"evaluation"/(split+"."+name+".json")
        if target.exists():assert json.loads(target.read_bytes())==compact
        else:save_json(target,compact)
        if ALL_NEW:
            target=OUTPUT/"score-vectors"/(split+"."+name+".zlib")
            if target.exists():assert zlib.decompress(target.read_bytes())==scores
            else:target.write_bytes(zlib.compress(scores,3))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("gate","fit","choose","screen","control","harvest"));ap.add_argument("--workers",type=int,choices=range(1,5),default=2)
    a=ap.parse_args();inputs();OUTPUT.mkdir(exist_ok=True)
    if a.stage=="gate":gate()
    if a.stage=="fit":fitting(a.workers)
    if a.stage=="choose":selecting(a.workers)
    if a.stage=="screen":
        groups={"reported":json.loads((FUEL/"reported-configs.json").read_bytes())["candidates"]}
        for split in ("dev","A","B"):
            run_table(groups,split,"ablations-"+split,a.workers)
        t=trials(("dev","C","D"),a.workers)
        # A and B already ran the full policy as arm 3 of the freshly computed four-way physical
        # comparison. These banks originally record actions and terminals, with no score vectors.
        for split in ("A","B"):
            t[split]=0
            inputs_by_id={r["name"]:r for r in trial_input(split)}
            for line in (FUEL/("reported-"+split+".jsonl")).read_bytes().splitlines():
                record=json.loads(line);arm=record["results"][3];row=inputs_by_id[record["name"]]
                assert record["geometry"]==row["geometry"]
                final={k:arm[k] for k in ("outcome","steps","refuels","repairs")}
                final.update(final_position=arm["xy"],final=arm["stocks"])
                trip=dict(split=split,name=row["name"],geometry=row["geometry"],initial=[row["fuel"],row["health"]],
                          tier=row["tier"],actions=bytes(map(int,arm["actions"])).hex(),final=final,source="reported full arm 3")
                save_json(OUTPUT/"evaluation"/(split+"."+row["name"]+".json"),trip)
                t[split]+=int(final["outcome"]=="SUCCESS")
        directory=STUDY/"wave4-training";directory.mkdir(exist_ok=True)
        for split in ("C","D"):
            with (directory/(split+".jsonl")).open("w",encoding="utf8") as f:
                for row in trial_input(split):
                    v=json.loads((OUTPUT/"evaluation"/(split+"."+row["name"]+".json")).read_bytes())
                    result=dict(geometry=v["geometry"],tier=row["tier"],**{k:v["final"][k] for k in ("outcome","steps","refuels","repairs")},actions=v["actions"])
                    f.write(json.dumps(result)+"\n")
        sys.path.insert(0,str(STUDY))
        import prepare_wave4
        prepare_wave4.ROOT=CLEAN
        prepare_wave4.DIP=STUDY
        prepare_wave4.main()
        decision=json.loads((STUDY/"wave4-decision.json").read_bytes())
        assert decision["totals"]==t
        save_json(OUTPUT/"promotion.json",decision)
    if a.stage in ("control","harvest"):
        assert json.loads((OUTPUT/"promotion.json").read_bytes())["promoted"]
        official_control(a.workers,harvest=a.stage=="harvest")
if __name__=="__main__":main()

