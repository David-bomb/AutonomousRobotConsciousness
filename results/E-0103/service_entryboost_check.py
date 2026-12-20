"""Перенос усиленного выбора станции на полную учебную поездку."""
from collections import Counter
from pathlib import Path
from protocol import HERE,digest,course,read
from service_entryboost48 import OUT
from frontier_data import FOLDER

def main():
    report=read(OUT/"nominations.json")
    data=read(FOLDER/"train.json")["native"]
    assert len(data)==960 and all("train"in r["name"]for r in data)
    assert read(OUT/"registration.json")["train"]==digest(FOLDER/"train.json")
    src=OUT/"direct"/"0"/"train-replay"/"rides.json"
    initial={t["name"]:t for t in read(src)}
    assert len(initial)==960 and sum(r["success"]for r in initial.values())==373
    final={}
    for candidate in report["points"]:
        if (HERE/"verified-target.json").exists():return
        tag=candidate["arm"]
        folder=OUT/tag/"0"
        receipt=read(folder/"train-replay/comparison.json")
        file=folder/"train-replay/rides.json"
        assert receipt==candidate["checked"] and receipt["tape"]==digest(file)
        assert candidate["weights"]==receipt["weights"]==digest(folder/"weights.pt")
        rides={t["name"]:t for t in read(file)}
        assert len(rides)==960
        counts=Counter()
        groups=Counter()
        for row in data:
            t=rides[row["name"]]
            base=initial[row["name"]]
            changed=t["commands"]!=base["commands"]
            up=int(t["success"] and not base["success"])
            down=int(base["success"] and not t["success"])
            if changed:
                j=next(j for j,(a,b)in enumerate(zip(t["commands"],base["commands"]))if a!=b)
                ride=course.CourseRide(row)
                for i,c in enumerate(t["commands"]):
                    if i==j:
                        w="".join(ride.view().window)
                        edge=w[:4]+w[5:]
                        assert "F" in edge or "R" in edge
                        groups["both" if "F"in edge and "R"in edge else ("fuel" if "F"in edge else "repair")]+=1
                    assert ride.step(int(c))[1]==(i+1==t["steps"])
                assert ride.record()==t
            else:assert t==base
            if up or down:assert changed
            counts.update(maps=1,won=t["success"],plus=up,minus=down,changed=changed,steps=t["steps"],limit=t["status"]=="LIMIT",
                visited_f=int(t["refuels"]>0),visited_r=int(t["repairs"]>0),both=int(t["refuels"]>0 and t["repairs"]>0),
                new_service=int((t["refuels"]>0 and not base["refuels"])or(t["repairs"]>0 and not base["repairs"])),
                lost_service=int((base["refuels"]>0 and not t["refuels"])or(base["repairs"]>0 and not t["repairs"])),
                gained_with_new=up*int((t["refuels"]>0 and not base["refuels"])or(t["repairs"]>0 and not base["repairs"])),
                failed_with_new=down*int((t["refuels"]>0 and not base["refuels"])or(t["repairs"]>0 and not base["repairs"])),
                both_on_wins=int(t["success"] and t["refuels"]and t["repairs"]>0))
        assert counts["steps"]==receipt["commands"]and counts["won"]==receipt["total"]["actual"]
        assert counts["plus"]==receipt["total"]["plus"]and counts["minus"]==receipt["total"]["minus"]
        assert sum(groups.values())==counts["changed"]
        final[tag]=dict(counts=counts,first_change=groups,source=digest(file))
        print(tag,{k:counts[k]for k in ("won","changed","both","new_service","lost_service","gained_with_new","failed_with_new","limit")},flush=True)
    course.register(OUT/"observed.json",dict(code=digest(Path(__file__)),source=digest(OUT/"nominations.json"),results=final,
        meaning="Compare at least one visit of each type per training map. First difference checks a service in an adjacent visible cell, including diagonals. Replay changed rides to physical end. Only results of the 960 native training tasks before GRPO."))
if __name__=="__main__":main()
