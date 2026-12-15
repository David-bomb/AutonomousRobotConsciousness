"""Достаточно ли двух изменённых ходов на двух последовательных развилках учебной карты?"""
from collections import Counter,defaultdict
import torch
from pathlib import Path
from service_forkgrade48 import tasks,inspect,view,OUT as BASE,SOURCE
from service_orbit46_replay import collect
from service_window_profile import observe
from protocol import HERE,course,digest,read
from service_leaf_training import policy
from policy_impl import MOVES

OUT=HERE/"secondfork48"

def original():
    summary=read(BASE/"result.json")
    assert summary["registration"]==digest(BASE/"registration.json") and read(BASE/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    data={}
    for f,h in summary["files"].items():
        assert digest(BASE/f)==h
        data.update(read(BASE/f))
    cases=[]
    for row,j,t in tasks():
        trial=data[row["task_id"]+"-"+str(j)]
        v=view(row,j,t)
        dx,dy=v.last_move.value
        side,=[d for d,m in enumerate(MOVES)if not observe(v,d)["hit"]and (m.value[0]*dx+m.value[1]*dy)==0]
        alt=trial["rides"][side]
        site=inspect(row,j,alt)
        cases.append((row,j,t,alt,site["later"]))
    return cases

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    cases=original()
    todo=[(row,next_step,alt)for row,j,t,alt,next_step in cases if next_step is not None]
    assert len(todo)==332
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),baseline=digest(BASE/"result.json"),
        train=digest(HERE/"train-pools.json"),collect=digest(HERE/"service_orbit46_replay.py"),first=digest(HERE/"service_forkgrade48.py"),
        design="Only train curriculum 4 and 5. Take the physically executed first turn. When original frozen actor visits a station and reaches a different junction, try every physical command at that junction, then original greedy continuation. Include prior successes and failures. Recheck all complete tapes from start. This is diagnostic training data, no updates, no assessment rows."))
    net=policy(actor,"cpu")
    counts=defaultdict(Counter)
    hashes={}
    for start in range(0,len(todo),10):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=todo[start:start+10]
        if not path.exists():course.register(path,collect(net,part))
        hashes[path.name]=digest(path)
        data=read(path)
        for row,j,t in part:
            z=data[row["task_id"]+"-"+str(j)]
            assert z["rides"][z["greedy"]]==t
            for d,rec in enumerate(z["rides"]):
                assert rec["commands"].startswith(t["commands"][:j]+str(d))
                e=course.CourseRide(row)
                for k,a in enumerate(rec["commands"]):assert e.step(int(a))[1]==(k+1==rec["steps"])
                assert e.record()==rec
            best=max(z["rides"],key=lambda w:w["actual_return"])
            for group in ("total","stage"+str(row["stage"]),row["family"]):
                counts[group].update(n=1,first=t["success"],any_win=best["success"],qualified=int(best["qualified"]),
                    new=int(best["success"]and not t["success"]),attempts=len(z["rides"]),
                    commands=sum(p["steps"] for p in z["rides"]),suffix=sum(p["steps"]-j for p in z["rides"]))
        if start%50==0:print(start,counts["total"],flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=hashes,counts=counts))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
