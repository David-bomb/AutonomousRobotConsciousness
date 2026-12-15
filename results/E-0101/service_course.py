"""Учебная последовательность от одного въезда на видимую станцию до двух обслуживаний."""
from pathlib import Path
from course import (HERE,CourseDeck,CourseRide,assess_rows,bank,digest,evaluate,learner_for,
                    locate,read,register,save,train,trainer,wave)
from maze.interface import Move


def task(row,level):
    original=tuple(row["grid"])
    a,b=locate(original,"A"),locate(original,"B")
    ux=(b[0]>a[0])-(b[0]<a[0])
    uy=(b[1]>a[1])-(b[1]<a[1])
    assert abs(ux)+abs(uy)==1
    along=lambda i:(a[0]+i*ux,a[1]+i*uy)
    span=abs(b[0]-a[0])+abs(b[1]-a[1])
    stations=[]
    for symbol in ("F","R"):
        x,y=locate(original,symbol)
        i=(x-a[0])*ux+(y-a[1])*uy
        jx,jy=along(i)
        length=abs(x-jx)+abs(y-jy)
        depth=min(level,length)
        stations.append((i,symbol,depth,(jx+depth*((x>jx)-(x<jx)),jy+depth*((y>jy)-(y<jy)))))
    stations.sort()
    i,s,depth,p=stations[0]
    ii,ss,dd,pp=stations[1]
    offset=min(i,level-1)
    start=along(i-offset)
    last=span if level==3 else min(ii-1,i+depth+3)
    goal=along(last)
    if start==goal:
        return None
    grid=[list(line.translate(str.maketrans("ABFR","...."))) for line in original]
    for ch,(x,y) in (("A",start),("B",goal),(s,p),(ss,pp)):
        assert grid[y][x]=="."
        grid[y][x]=ch
    d1=offset+depth
    fuel,health=(d1,100) if s=="F" else (100,(d1+1)//2)
    required=s
    if level==3 and row["stage"]==5 and len(row["required"])==2:
        d2=offset+2*depth+(ii-i)+dd
        if ss=="F":
            fuel=d2
        else:
            health=(d2+1)//2
        if offset+2*depth+(last-i)<= (fuel if ss=="F" else 2*health):
            return None
        required+=ss
    shortest=last-i+offset
    if shortest<= (fuel if s=="F" else 2*health):
        return None
    generated=dict(row,name=f"{row['name']}-service{level}",parent=row["name"],grid=["".join(line) for line in grid],
        fuel=fuel,health=health,shortest=shortest,required=required,stage=5 if len(required)==2 else 4)
    # Release each generated task only after the native simulator can finish it.
    # The policy receives no certificate or path during sampling or evaluation.
    ride=CourseRide(generated)
    for target in [p]+([pp] if len(required)==2 else [])+[goal]:
        while ride.env.position!=target:
            m=next(m for coord,d,m in wave(tuple(generated["grid"]),[ride.env.position]) if coord==target)
            ride.step(tuple(Move).index(m))
    assert ride.record()["success"] and ride.record()["services"]==required
    return generated


def main():
    root=HERE/"reinforce-service-course"
    if (root/"result.json").exists():
        return
    parents=[read(HERE/f"reinforce-mixed-{lr}"/"result.json") for lr in ("normal","low")]
    chosen=min(parents,key=lambda r:(-r["score"],r["collisions"]))
    source=(HERE/chosen["weights"]).parent
    register(root/"config.json",dict(code=digest(Path(__file__)),parent=chosen["weights"],hash=chosen["sha256"],
        method="reinforce",lr=.0001,service_depths=[1,2,3],selection="dev after all original 900",
        reason="zero visits on all 30 mandatory held-out service fields of observed GRPO; shorten first/second branch"))
    learner=learner_for("reinforce",.0001)
    trainer.restore(source/"state.pt.gz",learner)
    for group in learner.optim.param_groups:
        group["lr"]=.0001
    corpus=bank("train")
    stages=bank("stage")
    service=[r for r in corpus if r["stage"] in (4,5)]
    corridors=[r for r in corpus if r["stage"]==2][:48]
    weak={}
    previous=[]
    for level in range(1,6):
        folder=root/f"b{level:03}"
        if level<=3:
            base=[r for r in service if level==3 or r["stage"]==4]
            current=[r for src in base if (r:=task(src,level))]
            review=corridors if level==1 else previous[:80]
            extra=[]
        else:
            current=service if level==4 else corpus
            review=corridors
            extra=previous
        register(folder/"current-maps.json",current)
        weak=train(learner,current,review,extra,weak,folder,101995+level,"reinforce")
        if level<=3:
            previous=current
        weights=folder/"weights.pt"
        scores={}
        for s in (2,4,5,6):
            r=evaluate(learner.net,[x for x in stages if x["stage"]==s],folder/f"skill-{s}",weights)
            scores[s]=[r["successes"],r["qualified"]]
        save(folder/"verdict.json",dict(stages=scores))
        print("service",level,len(current),scores,flush=True)
    dev=evaluate(learner.net,assess_rows("dev"),root/"dev",weights)
    save(root/"result.json",dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
        blocks=5,weights=weights.relative_to(HERE).as_posix(),sha256=digest(weights)))


if __name__=="__main__":
    main()
