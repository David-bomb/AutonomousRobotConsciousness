"""Подходили ли три сборщика к настоящему финишу на прежде непройденных исходных картах."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import median
from frontier_data import FOLDER
from protocol import HERE,course,digest,read
from remaining_native_rollouts import OUT as BANK
from maze.interface import Move
from maze.grid import destination,wave

OUT=HERE/"remaining-finish-approach"
MOVES=tuple(Move)


def main():
    closed=read(BANK/"result.json")
    spec=dict(code=digest(Path(__file__)),collection=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),
              design="Audit all 96 completed sampled training rides per previously unsolved native parent. Re-drive each "
              "unique tape and verify every native terminal record. At nonterminal states measure closest Chebyshev and "
              "post-hoc wall-respecting geometric distance to the original B, independently of remaining stocks. At a "
              "cell with a legal edge to B, clone the full current simulation and try that one command in native physics "
              "to determine if a finish was still possible. Summarize maps where a genuine one-command finish was missed "
              "and how often paths never came within 2/4/8 legal moves among the 235 still-unsolved maps. Distances and "
              "counterfactual outcomes are diagnostic only. No planner label, synthetic training ride or dev interaction.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    summaries={}
    files={}
    for tid,hashes in closed["files"].items():
        if (HERE/"verified-target.json").exists(): return
        path=OUT/"cases"/(tid+".json")
        if not path.exists():
            row=tasks[tid]
            grid=row["grid"]
            fresh=course.CourseRide(row)
            goal=fresh.env.level.goal
            d={p:n for p,n,_ in wave(grid,[goal])}
            sources={}
            cache={}
            for actor,sha in hashes.items():
                f=BANK/"cases"/tid/(actor+".json")
                assert digest(f)==sha
                rows=[]
                for ride in read(f)["rides"]:
                    tape=ride["commands"]
                    if tape not in cache:
                        env=course.CourseRide(row)
                        closest=d[env.env.position]
                        visible=max(abs(a-b) for a,b in zip(env.env.position,goal))
                        opportunity=miss=0
                        for i,c in enumerate(tape):
                            p=env.env.position
                            closest=min(closest,d[p])
                            visible=min(visible,max(abs(a-b) for a,b in zip(p,goal)))
                            if d[p]==1:
                                a=next(j for j,m in enumerate(MOVES) if destination(grid,p,m)==goal)
                                twin=deepcopy(env)
                                _,done=twin.step(a)
                                if done and twin.record()["success"]:
                                    opportunity+=1
                                    miss+=int(a!=int(c))
                            assert env.step(int(c))[1]==(i+1==len(tape))
                        assert env.record()==ride and (not ride["success"] or opportunity>0)
                        cache[tape]=(ride,dict(closest=closest,chebyshev=visible,onedone=opportunity,missed=miss))
                    archived,metrics=cache[tape]
                    assert archived==ride
                    rows.append(metrics)
                sources[actor]=rows
            course.register(path,dict(task=tid,unique=len(cache),start_distance=d[fresh.env.position],actors=sources))
        f=read(path)
        files[tid]=digest(path)
        rs=[x for batch in f["actors"].values() for x in batch]
        assert len(rs)==96
        summaries[tid]=dict(family=tasks[tid]["family"],solved=tid in closed["new"],start=f["start_distance"],
                            closest=min(r["closest"] for r in rs),chebyshev=min(r["chebyshev"] for r in rs),
                            reachable_last=sum(r["onedone"]>0 for r in rs),missed_last=sum(r["missed"]>0 for r in rs))
    summary={}
    for kind in (True,False):
        vs=[v for v in summaries.values() if v["solved"]==kind]
        summary["solved" if kind else "unresolved"]=dict(maps=len(vs),within_one=sum(v["closest"]<=1 for v in vs),
                    adjacent_in_coordinates=sum(v["chebyshev"]<=1 for v in vs),actually_finishable=sum(v["reachable_last"]>0 for v in vs),
                    within_two=sum(v["closest"]<=2 for v in vs),within_four=sum(v["closest"]<=4 for v in vs),
                    within_eight=sum(v["closest"]<=8 for v in vs),median_closest=median(v["closest"] for v in vs),
                    median_start=median(v["start"] for v in vs),episodes_with_missed_finish=sum(v["missed_last"] for v in vs),
                    possible_by_family=dict(Counter(v["family"] for v in vs if v["reachable_last"])))
    assert summary["solved"]["maps"]==summary["solved"]["actually_finishable"]==22 and summary["unresolved"]["maps"]==235
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),summary=summary,parents=summaries,files=files))
    print("Physical approach to original B on the unsolved train geometries",summary,flush=True)


if __name__=="__main__": main()
