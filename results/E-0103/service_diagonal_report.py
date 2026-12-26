"""Частота реального движения по диагонали и различия на dev, только по уже записанным командам."""
from collections import Counter
from pathlib import Path
import sys
from service_diagonal_data import OUT
from protocol import DEV, HERE, course, digest, read

def compare(folder,rows):
    s=read(folder/"summary.json")
    assert s["weights"]==digest(folder/"weights.pt")
    counts=Counter()
    records={}
    for rec in read(folder/"dev/rides.json"):
        nm=rec["name"]
        assert nm not in records
        sim=course.CourseRide(rows[nm])
        attempts=useful=0
        for i,c in enumerate(rec["commands"],1):
            _,done=sim.step(int(c))
            assert done==(i==rec["steps"])
            if int(c)>=4:
                attempts+=1
                useful+=int(sim.view().moved)
        assert sim.record()==rec
        records[nm]=dict(attempts=attempts,moved=useful,steps=rec["steps"],success=rec["success"])
        counts.update(wins=rec["success"],steps=rec["steps"],bumps=rec["bumps"],diagonal_attempts=attempts,diagonal_moves=useful,
                      attempted_maps=int(attempts>0),moved_maps=int(useful>0),wins_with_move=int(useful>0 and rec["success"]))
    assert set(records)==set(rows) and counts["wins"]==s["dev"]
    return dict(folder=folder.relative_to(HERE).as_posix(),weights=s["weights"],tape=digest(folder/"dev/rides.json"),counts=counts,records=records)


def main():
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    tasks={r["name"]:course.enriched(r) for r in course.assess_rows("dev")}
    assert len(tasks)==100
    def report(key,raw,diagonal):
        result={}
        for arm,f in (("original",raw),("modified",diagonal)):
            result[arm]=compare(f,tasks)
            print(key,arm,result[arm]["counts"],flush=True)
        a,b=[v["records"] for v in result.values()]
        delta=Counter(str(a[k]["success"])+str(b[k]["success"]) for k in tasks)
        result["delta"]=delta
        result["gains_with_diagonal"]=sum((not a[k]["success"] and b[k]["success"] and b[k]["moved"]>0) for k in tasks)
        result["shorter_shared_wins"]=sum(a[k]["success"] and b[k]["success"] and a[k]["steps"]>b[k]["steps"] for k in tasks)
        print(delta,result["gains_with_diagonal"],result["shorter_shared_wins"],flush=True)
        course.register(OUT/"audit"/(key+".json"),dict(code=digest(Path(__file__)),bank=digest(DEV),**result))
    mode=sys.argv[1]
    if mode.startswith("prep-"):
        start=mode.split("-")[1]
        assert start in ("warm","cold")
        baseline=(HERE/"iterated-native/models/expanded/models/warm/8192" if start=="warm" else OUT/"raw/cold/models/cold/8192")
        report(mode,baseline,OUT/"diagonal"/start/"models"/start/"8192")
    else:
        assert mode.isdecimal() and int(mode) in (4096,16384,65536,131072)
        folder=lambda key:HERE/"runs"/f"grpo-g4-{key}-s95002-elite-transfer"/mode
        report("warm-"+mode,folder("iter-expanded"),folder("diagonal-diagonal-warm"))
        report("cold-"+mode,folder("diagonal-raw-cold"),folder("diagonal-diagonal-cold"))


if __name__=="__main__":
    main()
