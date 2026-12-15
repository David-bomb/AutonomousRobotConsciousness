"""Выбор только по dev. Тренеру из зачёта возвращается признак достижения 50."""
import sys
from pathlib import Path
from course import (HERE,ROOT,VALID_HASH,CourseRide,assess_rows,digest,enriched,learning,
                    note,read,register,save,torch,trainer)


def scored_decision(dest):
    nomination = read(dest/"nomination.json")
    nominee = nomination["nominee"]
    weights = digest(HERE/nominee["weights"])
    if weights != nominee["sha256"] or nomination["validation"] != VALID_HASH:
        raise ValueError("Frozen weights or validation bank differ from the nomination")
    names = [row["name"] for row in assess_rows("official")]
    files = [dest/"rides"/f"{i:03}.json" for i in range(len(names))]
    if len(names) != 100 or len(set(names)) != 100 or set(files) != set((dest/"rides").glob("*.json")):
        raise ValueError("Expected exactly one saved ride for each of the 100 validation maps")
    wins = 0
    for name, file in zip(names, files):
        ride = read(file)
        status = ride["status"]
        won = status == "SUCCESS"
        if (ride["name"] != name or status not in {"SUCCESS", "EMPTY", "BROKEN", "LIMIT"}
                or type(ride["success"]) not in (int, bool) or ride["success"] != int(won)):
            raise ValueError("Saved ride has an unexpected map or inconsistent terminal outcome")
        wins += won
    return dict(threshold_reached=wins >= 50, total=len(names), weights=weights)


def verified_decision(dest):
    decision = read(dest/"decision.json")
    if type(decision["threshold_reached"]) is not bool or decision != scored_decision(dest):
        raise ValueError("Saved threshold decision differs from the scored rides")
    return decision


@torch.no_grad()
def official(method, names):
    dest=HERE/"official"/method
    records=[]
    for name in names:
        r=read(HERE/name/"result.json")
        if r["eligible"]:
            f=HERE/r["weights"]
            assert digest(f)==r["sha256"]
            records.append(dict(name=name,weights=r["weights"],sha256=r["sha256"],dev=r["score"],bump=r["collisions"]))
    chosen=min(records,key=lambda r:(-r["dev"],r["bump"],names.index(r["name"])))
    if (dest/"decision.json").exists():
        nomination=read(dest/"nomination.json")
        if nomination["candidates"]!=records or nomination["nominee"]!=chosen:
            raise ValueError("Candidates differ from the completed nomination")
        return verified_decision(dest)["threshold_reached"]
    code=[Path(__file__),HERE/"course.py",HERE/"route_length.py",ROOT/"results/E-0094/policy_impl.py",
          ROOT/"results/E-0095/runtime.py",ROOT/"results/E-0094/episodes.py",
          ROOT/"results/E-0018/policy.py",*(ROOT/"maze"/f"{part}.py" for part in ("environment","memory","grid","levels","interface"))]
    register(dest/"nomination.json",dict(candidates=records,nominee=chosen,validation=VALID_HASH,
        sources={p.relative_to(ROOT).as_posix():digest(p) for p in code},mode="greedy unmasked 8 actions, 1 ride per map"))
    # The validation loader is called only after registration of a fixed candidate.
    rows=assess_rows("official")
    assert len(rows)==len({r["name"] for r in rows})==100
    weights=HERE/chosen["weights"]
    model=learning.Learner(dict(method="sarsa",batch=48,lr=.0001,epsilon=[0.,0.])).net
    model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
    model.eval()
    note(dest,"official-start",dict(weights=chosen["sha256"]))
    files=[dest/"rides"/f"{i:03}.json" for i in range(100)]
    for start in range(0,len(rows),16):
        active=[(i,CourseRide(enriched(rows[i]))) for i in range(start,min(100,start+16)) if not files[i].exists()]
        cache={}
        while active:
            views=[r.view() for _,r in active]
            missing=list(dict.fromkeys(v for v in views if v not in cache))
            if missing:
                pred=model(*trainer.tensors([trainer.encode(v) for v in missing])).argmax(1).tolist()
                cache.update(zip(missing,pred))
            keep=[]
            for (i,r),v in zip(active,views):
                if r.step(cache[v])[1]:
                    save(files[i],r.record())
                else:
                    keep.append((i,r))
            active=keep
    decision=scored_decision(dest)
    passed=decision["threshold_reached"]
    save(dest/"decision.json",decision)
    note(dest,"official-end",dict(threshold_reached=passed,total=100))
    return passed


if __name__=="__main__":
    names=sys.argv[2:]
    if sys.argv[1]=="sarsa":
        names.append("sarsa-local-detours")
        # Complete additional registered comparisons in a separate training
        # process before the nomination and before the official loader can run.
        if not (HERE/"feasibility-repair.json").exists():
            import subprocess
            subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"repair_data.py")],check=True)
        names+=["sarsa-mixed-normal-feasible","sarsa-mixed-low-feasible","sarsa-families-feasible"]
    if sys.argv[1]=="q":
        import subprocess
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"hindsight.py")],check=True)
        names+=["q-replay-control","q-replay-achieved"]
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"q_service.py")],check=True)
        names.append("q-service-adaptive")
    if sys.argv[1]=="grpo":
        import subprocess
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"group_curriculum.py")],check=True)
        names.append("grpo-adaptive-distance")
    if sys.argv[1]=="reinforce":
        import subprocess
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"service_course.py")],check=True)
        names.append("reinforce-service-course")
    print("threshold_reached",official(sys.argv[1],names))
