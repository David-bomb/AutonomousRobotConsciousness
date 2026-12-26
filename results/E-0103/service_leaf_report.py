"""Изменился ли путь уже до тупика и что последовало за физическим выходом?"""
from collections import Counter
from pathlib import Path
import sys
from service_leaf_training import OUT
from service_stuck_profile import degrees
from protocol import DEV, HERE, SEED, course,digest,read


def examine(row,rec):
    drive=course.CourseRide(row)
    states={}
    pos=[]
    leaves=[]
    moves=[]
    loop=None
    for i,c in enumerate(rec["commands"]):
        v=drive.view()
        pos.append(v.position)
        if loop is None and v in states:
            j=states[v]
            loop=("stationary" if j+1==i else "moving",j,i)
        states[v]=i
        leaf=i>0 and degrees(v)==1
        if leaf:leaves.append(i)
        assert drive.step(int(c))[1]==(i+1==rec["steps"])
        if leaf and drive.view().moved:moves.append(i)
    pos.append(drive.view().position)
    assert drive.record()==rec and (not rec["success"] or not loop)
    result=dict(success=rec["success"],bumps=rec["bumps"],loop=loop,
        arrival=leaves[0] if leaves else None,departure=moves[0] if moves else None)
    if moves:
        j=moves[0]
        result["returns"]=pos[j] in pos[j+2:]
        result["immediate"]=pos[j] in pos[j+2:j+3]
    return result


def compare(rows,path,base):
    files={}
    for arm,folder in (("base",base),("branch",path)):
        summary=read(folder/"summary.json")
        assert digest(folder/"weights.pt")==summary["weights"]
        data={t["name"]:t for t in read(folder/"dev/rides.json")}
        assert set(data)==set(rows) and sum(x["success"] for x in data.values())==summary["dev"]
        files[arm]=dict(folder=folder.relative_to(HERE).as_posix(),weights=summary["weights"],
            tape=digest(folder/"dev/rides.json"),data=data)
    total=Counter()
    details={}
    for name,row in rows.items():
        a,b=[f["data"][name] for f in files.values()]
        x=examine(row,a)
        y=examine(row,b)
        at=next((i for i,(l,r) in enumerate(zip(a["commands"],b["commands"])) if l!=r),None)
        assert at is not None or a==b
        before=at is not None and (x["arrival"] is None or at<x["arrival"])
        status=str(a["success"])+str(b["success"])
        total.update([status])
        if before:total[status+"_earlier_or_no_leaf"]+=1
        if x["arrival"] is not None:
            total["control_leaves"]+=1
            if before:total["early_change"]+=1
        if y["departure"] is not None:
            total.update(exited=1,won_after_exit=y["success"],returned=int(y["returns"]),immediate=int(y["immediate"]))
        if y["loop"]:total[y["loop"][0]]+=1
        if x["loop"] and x["loop"][0]=="stationary" and x["arrival"] is not None:
            total["old_stuck"]+=1
            if not before and y["departure"] is not None:
                total.update(exit_shared=1,won_shared=y["success"],back_shared=int(y["returns"]))
        details[name]=dict(original=x,modified=y,first_change=at)
    for f in files.values():del f["data"]
    return dict(counts=total,details=details,inputs=files)


def main():
    key=sys.argv[1]
    assert digest(DEV)==read(HERE/"data-check.json")["dev"]
    rows={r["name"]:course.enriched(r) for r in course.assess_rows("dev")}
    assert len(rows)==100
    if key in ("32","128","512","2048"):
        paths={str(n):OUT/f"n{n}/models/warm"/key for n in (0,4,16)}
    else:
        assert key=="online16384"
        paths={tag.split("leaves-")[1]:HERE/"runs"/f"grpo-g4-{tag}-s{SEED}-elite-transfer/16384" for tag in read(OUT/"nominations.json")["nominees"]}
    for tag,path in paths.items():
        result=compare(rows,path,paths["0"])
        course.register(OUT/"audit"/(key+"-"+tag+".json"),dict(code=digest(Path(__file__)),bank=digest(DEV),**result))
        print(tag,result["counts"],flush=True)


if __name__=="__main__":main()
