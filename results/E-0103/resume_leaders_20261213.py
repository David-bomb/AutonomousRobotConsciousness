"""Независимая новая проверка исходного лидера и трёх новых максимумов из весов на CPU."""
from collections import Counter
from pathlib import Path
import torch
from protocol import DEV, HERE, course, digest, read
from policy_impl import load_policy, MOVES
from resume_audit_20261213 import REPORT
from service_skills_maps import freeze, OUT


def recordings(key):
    tapes=read(HERE/key/"dev/rides.json")
    return {t["name"]:t for t in tapes}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    info=read(REPORT/"inventory.json")
    original=read(HERE/"service-stage/design.json")["donors"]["side39"]
    fresh=info["inventory"][OUT.name]["leaders"]
    files={original:info["inventory"][HERE.name]["leaders"][original],**fresh}
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    maps={v["name"]:course.enriched(v) for v in course.assess_rows("dev")}
    assert len(maps)==100
    results={}
    for folder,h in files.items():
        path=HERE/folder
        s=read(path/"summary.json")
        assert digest(path/"weights.pt")==s["weights"]==h
        choose=load_policy(path/"weights.pt")
        expected=recordings(folder)
        assert set(expected)==set(maps)
        checks=Counter()
        for name,row in maps.items():
            t=expected[name]
            env=course.CourseRide(row)
            for i,c in enumerate(t["commands"],1):
                act=MOVES.index(choose(env.view()))
                assert act==int(c),(folder,name,i,c,act)
                _,done=env.step(act)
                assert done==(i==t["steps"])
            assert env.record()==t
            checks.update(n=1,commands=t["steps"],wins=t["success"])
        assert checks["wins"]==s["dev"]
        results[folder]=dict(weights=h,tapes=digest(path/"dev/rides.json"),checks=checks)
        print(folder,checks,flush=True)
    ref,alt=[recordings(v[-1]["folder"]) for v in read(OUT/"margin-order/report.json")["results"].values()]
    assert set(ref)==set(maps)==set(alt)
    delta=Counter(str(ref[k]["success"])+str(alt[k]["success"]) for k in maps)
    changes={k:[[a[k][j] for j in ("status","steps","services")] for a in (ref,alt)]
             for k in sorted(maps) if ref[k]["success"]!=alt[k]["success"]}
    freeze(REPORT/"cpu-check.json",dict(code=digest(Path(__file__)),bank=digest(DEV),inventory=digest(REPORT/"inventory.json"),
        fresh_greedy_cpu=results,order_check=dict(pairs=delta,control_vs_ordered=changes)))
    print(delta,changes,flush=True)


if __name__=="__main__":
    main()
