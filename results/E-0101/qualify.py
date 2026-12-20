"""Выбор только по dev. Тренеру из зачёта возвращается признак достижения 50."""
import sys
from pathlib import Path
from matrix import candidate_names
from course import (HERE,ROOT,VALID_HASH,CourseRide,assess_rows,digest,enriched,learning,
                    check_ride,note,read,register,save,torch,trainer)
from block_restore import require_plan, check_candidate
import course


def dev_result(dest,weights):
    return course.evaluate(None,course.assess_rows("dev"),dest,weights)


def selection(method):
    records=[]
    for name in candidate_names(method):
        r=read(HERE/name/"result.json")
        check_candidate(HERE,HERE/name,r,dev_result)
        if r["eligible"]:
            records.append(dict(name=name,weights=r["weights"],sha256=r["sha256"],dev=r["score"],bump=r["collisions"]))
    if not records:
        raise ValueError("No eligible candidate for this method")
    # min retains the first registered candidate on an exact tie.
    return records,min(records,key=lambda r:(-r["dev"],r["bump"]))


def saved_rides(dest,rows,*,partial):
    signature=digest(dest/"nomination.json")
    files=[dest/"rides"/f"{i:03}.json" for i in range(len(rows))]
    saved=set((dest/"rides").glob("*.json"))
    if (len(rows)!=100 or len({r["name"] for r in rows})!=100 or not saved<=set(files)
            or (not partial and saved!=set(files))):
        raise ValueError("Expected one saved ride per registered validation map")
    wins=0
    for row,file in zip(rows,files,strict=True):
        if file not in saved:
            continue
        ride=read(file)
        if ride.pop("nomination_sha256",None)!=signature or ride.get("name")!=row["name"]:
            raise ValueError("Ride does not belong to this nomination and map")
        check_ride(ride,row)
        wins+=ride["status"]=="SUCCESS"
    return files,wins,signature


def scored_decision(dest):
    nomination = read(dest/"nomination.json")
    records, chosen = selection(dest.name)
    if (nomination["candidates"] != records or nomination["nominee"] != chosen
            or nomination["validation"] != VALID_HASH):
        raise ValueError("Frozen nomination differs from the method's dev selection")
    weights = chosen["sha256"]
    files,wins,_=saved_rides(dest,assess_rows("official"),partial=False)
    return dict(threshold_reached=wins >= 50, total=len(files), weights=weights)


def verified_decision(dest):
    decision = read(dest/"decision.json")
    if type(decision["threshold_reached"]) is not bool or decision != scored_decision(dest):
        raise ValueError("Saved threshold decision differs from the scored rides")
    return decision


@torch.no_grad()
def official(method):
    dest=HERE/"official"/method
    require_plan(dest/"nomination.json",dest/"rides",dest/"decision.json")
    if (dest/"decision.json").exists():
        return verified_decision(dest)["threshold_reached"]
    records,chosen=selection(method)
    code=[Path(__file__),HERE/"course.py",HERE/"route_length.py",ROOT/"results/E-0094/policy_impl.py",
          ROOT/"results/E-0095/runtime.py",ROOT/"results/E-0094/episodes.py",
          ROOT/"results/E-0018/policy.py",*(ROOT/"maze"/f"{part}.py" for part in ("environment","memory","grid","levels","interface"))]
    register(dest/"nomination.json",dict(candidates=records,nominee=chosen,validation=VALID_HASH,
        sources={p.relative_to(ROOT).as_posix():digest(p) for p in code},mode="greedy unmasked 8 actions, 1 ride per map"))
    # The validation loader is called only after registration of a fixed candidate.
    rows=assess_rows("official")
    files,_,signature=saved_rides(dest,rows,partial=True)
    weights=HERE/chosen["weights"]
    model=learning.Learner(dict(method="sarsa",batch=48,lr=.0001,epsilon=[0.,0.])).net
    model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
    model.eval()
    note(dest,"official-start",dict(weights=chosen["sha256"]))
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
                    save(files[i],dict(r.record(),nomination_sha256=signature))
                else:
                    keep.append((i,r))
            active=keep
    decision=scored_decision(dest)
    passed=decision["threshold_reached"]
    save(dest/"decision.json",decision)
    note(dest,"official-end",dict(threshold_reached=passed,total=100))
    return passed


if __name__=="__main__":
    if sys.argv[2:] != candidate_names(sys.argv[1],full=False):
        raise ValueError("Unexpected candidate list")
    if sys.argv[1]=="sarsa":
        # Complete additional registered comparisons in a separate training
        # process before the nomination and before the official loader can run.
        if not (HERE/"feasibility-repair.json").exists():
            import subprocess
            subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"repair_data.py")],check=True)
    if sys.argv[1]=="q":
        import subprocess
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"hindsight.py")],check=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"q_service.py")],check=True)
    if sys.argv[1]=="grpo":
        import subprocess
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"group_curriculum.py")],check=True)
    if sys.argv[1]=="reinforce":
        import subprocess
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"service_course.py")],check=True)
    print("threshold_reached",official(sys.argv[1]))
