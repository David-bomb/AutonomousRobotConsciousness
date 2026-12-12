"""Проверить реальные шаги от финиша на измеренных парах одинаковой длины."""
from collections import Counter, defaultdict
from pathlib import Path

from detour_varied_goals import OUT
from protocol import HERE, course, digest, read


def describe(row,record):
    env=course.CourseRide(row)
    gx,gy=course.locate(row["grid"],"B")
    def radius():
        x,y=env.view().position
        return max(abs(x-gx),abs(y-gy))
    before=radius()
    outward=0
    for j,c in enumerate(record["commands"],1):
        assert env.step(int(c))[1]==(j==record["steps"])
        after=radius()
        assert abs(after-before)<=1
        outward+=after>before
        before=after
    assert env.record()==record
    win=bool(record["success"])
    shortest=win and record["steps"]==row["feasible_length"]
    return Counter(rides=1,commands=record["steps"],wins=win,shortest=shortest,outward_taken=outward>0,
                   wins_with_outward=win and outward>0,wins_without_outward=win and not outward,
                   losses_with_outward=not win and outward>0,losses_without_outward=not win and not outward,
                   shortest_without_outward=shortest and not outward,bumps=record["bumps"])


def main():
    pairs=read(OUT/"pairs.json")
    base=read(OUT/"baseline-result.json")
    course.register(OUT/"trace-registration.json",dict(code=digest(Path(__file__)),bank=digest(OUT/"pairs.json"),
                    baseline=digest(OUT/"baseline-result.json"),question="Of successful and unsuccessful matched rides, how many physically increased Chebyshev distance to B? Repeat the paired comparison conditional on matching direct-heading legality. Descriptive training/holdout analysis only."))
    report={}
    for split in ("train","probe"):
        tids=sorted(pairs["parents"][split])
        selected=[read(OUT/split/(t+".json"))["pair"]["heading_matched"] for t in tids]
        banks=read(OUT/(split+".json"))
        strata={s:{b:Counter() for b in banks} for s in ("all","same_heading_legality")}
        paired=defaultdict(Counter)
        outcomes={}
        for band,rows in banks.items():
            records=[r for file in sorted((OUT/"baseline"/split/band).glob("*.json")) for r in read(file)]
            assert len(rows)==len(records)==len(tids)
            outcomes[band]=[]
            for tid,m,row,ride in zip(tids,selected,rows,records,strict=True):
                if (HERE/"verified-target.json").exists(): return
                assert pairs["parents"][split][tid][band]==row["task_id"] and ride["name"]==row["name"]
                c=describe(row,ride)
                strata["all"][band].update(c)
                if m: strata["same_heading_legality"][band].update(c)
                outcomes[band].append(ride["success"])
            assert strata["all"][band]["wins"]==base["scores"][split]["all"][band]
        assert strata["all"]["outward"]["shortest_without_outward"]==0
        for m,a,b in zip(selected,outcomes["flat"],outcomes["outward"],strict=True):
            outcome="both" if a and b else "flat_only" if a else "outward_only" if b else "neither"
            paired["all"][outcome]+=1
            if m: paired["same_heading_legality"][outcome]+=1
        report[split]=dict(strata=strata,paired=paired)
        print(split,"same heading",paired["same_heading_legality"],"outward",strata["all"]["outward"],flush=True)
    course.register(OUT/"trace-profile.json",dict(registration=digest(OUT/"trace-registration.json"),splits=report))


if __name__=="__main__": main()
