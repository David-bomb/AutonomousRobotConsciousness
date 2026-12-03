"""Aggregate registered records after S07. This command never runs an environment."""
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE/"runs"
ROOT=HERE.parents[1]
ACTORS=["G05","E24","E27","E35"]

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]

def keyed(seq):
    index={r["name"]:r for r in seq}
    assert len(index)==len(seq)
    return index

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")

def paired(left,right):
    assert set(left)==set(right)
    return dict(n=len(left),before=sum(left.values()),after=sum(right.values()),
                gained=sorted(k for k in left if right[k] and not left[k]),
                lost=sorted(k for k in left if left[k] and not right[k]))

def teacher_block(names,single,search):
    count=Counter()
    for name in names:
        rr=single[name]["routes"];r=search[name]
        for actor,route in zip(ACTORS,rr):
            count[actor]+=route["success"]
        count["union"]+=r["single"];count["teacher"]+=r["winner"] is not None
        count["new"]+=r["new"];count["branch_trips"]+=len(r["trials"])
        count["branch_steps"]+=sum(t["steps"] for t in r["trials"])
        count["single_steps"]+=sum(t["steps"] for t in rr)
        if r["new"]:count[f'switches_{len(r["winner"]["schedule"])-1}']+=1
        assert bool(r["winner"])==bool(r["single"] or r["new"])
    return dict(n=len(names),**count)

def physical_stats(rr):
    return dict(n=len(rr),success=sum(r["success"] for r in rr),steps=sum(r["steps"] for r in rr),
                statuses=dict(Counter(r["status"] for r in rr)),
                families={f:sum(r["success"] for r in rr if r["family"]==f) for f in sorted({r["family"] for r in rr})},
                stale_revisits=sum(r.get("stale_revisits",0) for r in rr))

def main():
    s=keyed(rows(RUN/"S01/singles.jsonl"));q=keyed(rows(RUN/"S02/search.jsonl"))
    labels=keyed(rows(RUN/"S03/labels.jsonl"))
    assert set(s)==set(q)==set(labels) and len(s)==400
    searches={};comparison={};new_held={}
    for subset in ("all","fit","held"):
        names=[n for n in s if subset=="all" or s[n]["subset"]==subset]
        searches[subset]=dict(total=teacher_block(names,s,q),
          by_family={f:teacher_block([n for n in names if s[n]["family"]==f],s,q)
                     for f in sorted({s[n]["family"] for n in names})})
    held=[n for n in s if s[n]["subset"]=="held"]
    teacher_truth={n:bool(q[n]["winner"]) for n in held}
    held_baseline={n:s[n]["routes"][0]["success"] for n in held}
    sets={}
    for tag in ("S00","S05","S07"):
        dev=rows(RUN/tag/"dev.jsonl")
        sets[(tag,"dev")]={r["name"]:r["success"] for r in dev}
        comparison[tag]=dict(dev=physical_stats(dev))
        if tag=="S00":
            sets[(tag,"held")]=held_baseline
            comparison[tag]["held"]=physical_stats([dict(s[n]["routes"][0],family=s[n]["family"]) for n in held])
            comparison[tag]["held"].pop("stale_revisits")
            continue
        free=keyed(rows(RUN/tag/"held.jsonl"));sets[(tag,"held")]={n:r["success"] for n,r in free.items()}
        comparison[tag]["held"]=physical_stats(list(free.values()))
        agreement=rows(RUN/tag/"held-cpu-forced.jsonl")
        paired_rows=[]
        for r in agreement:
            n=r["name"];ref=q[n]["winner"]["moves"];actual=free[n]["moves"]
            diff=next((i for i,(a,b) in enumerate(zip(ref,actual)) if a!=b),None)
            if diff is None and len(ref)!=len(actual):diff=min(len(ref),len(actual))
            assert diff==r["first_mismatch"]
            paired_rows.append(dict(**r,first_free_deviation=diff,free_success=free[n]["success"],
                                    free_status=free[n]["status"],schedule=q[n]["winner"]["schedule"]))
        new_held[tag]=[r for r in paired_rows if r["new"]]
        comparison[tag]["performance_on_teacher_successes"]=dict(
            teacher_cases=len(paired_rows),free_finishes=sum(r["free_success"] for r in paired_rows),
            exact_free_route=sum(r["first_free_deviation"] is None for r in paired_rows),
            saved_input_steps=sum(r["n"] for r in paired_rows),saved_input_matches=sum(r["correct"] for r in paired_rows),
            switches=sum(r["switches"] for r in paired_rows),correct_at_switch=sum(r["correct_at_switch"] for r in paired_rows),
            after_switch=sum(r["after_switch"] for r in paired_rows),correct_after_switch=sum(r["correct_after_switch"] for r in paired_rows),
            new=len(new_held[tag]),new_reproduced=sum(r["free_success"] for r in new_held[tag]))
        comparison[tag]["paired_with_teacher"]=paired(teacher_truth,sets[tag,"held"])
        comparison[tag]["paired_with_singleton_union"]=paired({n:q[n]["single"] for n in held},sets[tag,"held"])
        write(HERE/(tag+"-held-free-vs-forced.json"),paired_rows)
    changes={}
    for ds in ("dev","held"):
        changes[ds]={a+"-"+b:paired(sets[a,ds],sets[b,ds]) for a,b in (("S00","S05"),("S05","S07"),("S00","S07"))}
    ppo=[r for stage in ("S06P","S06T") for f in sorted((RUN/stage).glob("episodes-*.json")) for r in read(f)]
    assert len(ppo)==len({r["name"] for r in ppo})==200 and set(s).isdisjoint(r["name"] for r in ppo)
    result=dict(teachers=searches,student=comparison,paired=changes,new_held=new_held,
                conflicts=read(RUN/"S03/conflicts.json"),ppo=physical_stats(ppo),
                imitation_pilot=read(RUN/"S04P/delta.json"),rl_pilot=read(RUN/"S06P/delta-01.json"))
    write(HERE/"paired-results.json",result)
    manifest={k:v for k,v in read(RUN/"S07/inputs.json").items()
              if (k.startswith("maze/") or k.startswith("results/E-0021/conditional/guarded/")
                  or k in ("results/E-0018/policy.py","results/E-0042/policy_impl.py",
                           "results/E-0032/policy_impl.py","results/E-0032/runs/Z01T/update-3000.pt",
                           "results/E-0021/conditional/runs/dagger-frozen.pt"))}
    for p in (HERE/"replay_dev.py",RUN/"S07/dev.jsonl",RUN/"S06T/frozen.pt",ROOT/"results/E-0018/data/dev.jsonl"):
        manifest[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    write(HERE/"handoff-manifest.json",dict(code_and_data=manifest,dev_reference="runs/S07/dev.jsonl",
          weights="runs/S06T/frozen.pt",score=comparison["S07"]["dev"]["success"],run="S07"))
    print(json.dumps({s:searches[s]["total"] for s in searches}))
    print({t:(v["dev"]["success"],v["held"]["success"]) for t,v in comparison.items()})

if __name__=="__main__":
    main()
