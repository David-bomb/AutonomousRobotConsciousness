"""Аудит проигранных поездок 46. Только native train и сохранённый разрешённый dev."""
from collections import Counter
from pathlib import Path
from service_entry46 import OUT as RUNS,SOURCE
from service_stuck_profile import degrees
from frontier_data import FOLDER
from protocol import DEV,HERE,course,digest,read
from policy_impl import MOVES
from maze.grid import destination

OUT=HERE/"end46"

def analyze(row,tape):
    ride=course.CourseRide(row)
    seen={}
    visits=Counter()
    best=999
    cells=Counter()
    prev=None
    record={}
    for i,c in enumerate(tape["commands"]):
        v=ride.view()
        if v in seen:
            if "period" not in record:
                record.update(enter=seen[v],period=i-seen[v],repeats_on_service=v.window[1][1] in "FR")
            assert tape["commands"][seen[v]]==c
        else:
            seen[v]=i
            dist=max(abs(v.dx),abs(v.dy))
            best=min(best,dist)
            if dist==1:
                assert v.window[1+v.dy][1+v.dx]=="B"
                act=next(j for j,m in enumerate(MOVES) if m.value==(v.dx,v.dy))
                if destination(v.window,(1,1),MOVES[act]) is not None:
                    visits["visible"]+=1
                    if int(c)!=act:visits["missed"]+=1
                else:visits["blocked"]+=1
            if prev is not None and v.moved:
                if (-v.last_move.value[0],-v.last_move.value[1])==MOVES[int(c)].value:visits["back"]+=1
                if degrees(v)==1:visits["dead"]+=1
            if v.window[1][1] in "FR":visits["service"]+=1
            if v.moved==False:visits["after_hit"]+=1
            if cells[v.position]>0:visits["revisit"]+=1
            cells[v.position]+=1
        prev=v
        assert ride.step(int(c))[1]==(i+1==tape["steps"])
    assert ride.record()==tape
    return dict(**record,nearest=best,unique=len(seen),visits=visits,success=tape["success"],family=tape["family"],status=tape["status"])

def summarize(rows,records):
    by_name={}
    total=Counter()
    failures=Counter()
    for row in rows:
        rec=records[row["name"]]
        z=analyze(row,rec)
        by_name[row["name"]]=z
        total.update(n=1,won=rec["success"],commands=rec["steps"],unique=z["unique"])
        if not rec["success"]:
            failures.update(n=1,cycle=int("period" in z),stationary=int(z.get("period")==1),
                            on_service=int(z.get("repeats_on_service",False)),within_two=int(z["nearest"]<=2),within_four=int(z["nearest"]<=4),
                            within_eight=int(z["nearest"]<=8),**{k:int(bool(z["visits"][k])) for k in ("missed","blocked","back","dead","service","after_hit","revisit")})
    return dict(total=total,loss=failures,details=by_name)

def main():
    actor=SOURCE/"weights.pt"
    base=read(RUNS/"native/result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(RUNS/"registration.json")==base["registration"] and read(RUNS/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(RUNS/"native/result.json"),dev=digest(DEV),dev_tape=digest(SOURCE/"dev/rides.json"),
        design="Descriptive counts on actual train and dev recordings at 46. Reproduce all physical outcomes. Never export dev to training."))
    original={}
    for file,h in base["files"].items():
        f=RUNS/"native"/file
        assert digest(f)==h
        for t in read(f):original[t["name"]]=t
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(original)==960 and all("train" in row["name"] for row in rows)
    by={}
    for name,bank,tapes in (("train",rows,original),("dev",[course.enriched(x) for x in course.assess_rows("dev")],{t["name"]:t for t in read(SOURCE/"dev/rides.json")})):
        q=summarize(bank,tapes)
        print(name,q["total"],q["loss"],flush=True)
        course.register(OUT/(name+".json"),q)
        by[name]=digest(OUT/(name+".json"))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),hashes=by))

if __name__=="__main__":main()
