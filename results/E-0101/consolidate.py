"""После 16/16 в коридорах усилить повтор текущего и предыдущих навыков."""
from pathlib import Path
from course import (HERE,E100,BASE_SEED,CourseDeck,bank,digest,evaluate,learner_for,lines,
                    note,passed,previous,read,register,save,short_map,train,trainer,assess_rows)


def main():
    root=HERE/"sarsa-retention-low"
    if (root/"result.json").exists():
        return
    src=HERE/"sarsa-course-normal/b008-s2-n120-r1"
    learner=learner_for("sarsa",.00006)
    trainer.restore(src/"state.pt.gz",learner)
    for group in learner.optim.param_groups:
        group["lr"]=.00006
    register(root/"config.json",dict(source=digest(src/"weights.pt"),code=digest(Path(__file__)),
        reason="16/16 stage 2, all 48 open finishes but 42 qualified",lr=.00006,lambda_sarsa=.85,
        stages=list(range(2,7)),selection="first simultaneous pass; mixed curriculum candidates selected on dev"))
    data=bank("train")
    val=bank("stage")
    opened=read(E100/"training-bank.json")
    open_val=lines(previous.E96/"stage.jsonl")
    pools={s:[r for r in data if r["stage"]==s] for s in range(2,7)}
    familiar=[r for t,n in ((1,80),(2,160),(3,32)) for r in [v for v in opened if v["tier"]==t][:n]]
    weak={}
    number=0
    for s in range(2,7):
        sizes={2:(32,64,120),3:(18,36,80,160),4:(20,40,80,160),5:(20,40,80,180),6:(20,50,100,200)}[s]
        for i,n in enumerate(sizes):
            current=pools[s][:n]
            for repeat in range(2):
                number+=1
                dest=root/f"b{number:03}-s{s}-n{n}-r{repeat}"
                # Put the broad, previously acquired open-field sample in the primary deck on
                # repair blocks. This gives former skills their own queue of difficult rides.
                active=(familiar+current) if repeat==0 else current
                prior=current if repeat==0 else familiar
                variants=[]
                if s>=3:
                    radius=(3,6,9,16)[i]
                    variants=[v for r in current if (v:=short_map(r,BASE_SEED+number,radius))]
                weak=train(learner,active,prior,variants,weak,dest,BASE_SEED+500+number,"sarsa")
                w=dest/"weights.pt"
                open_stats=evaluate(learner.net,open_val,dest/"open",w)
                ok=open_stats["qualified"]==48
                checks={}
                for t in range(2,s+1):
                    d=dest/("stage" if t==s else f"retain-{t}")
                    stats=evaluate(learner.net,[r for r in val if r["stage"]==t],d,w)
                    gate=passed(t,read(d/"rides.json"))
                    checks[str(t)]=dict(finish=stats["successes"],qualified=stats["qualified"],passed=gate)
                    ok=ok and gate
                info=dict(stage=s,block=number,open=open_stats["qualified"],checks=checks,passed=ok)
                save(dest/"verdict.json",info)
                print("consolidation",info,flush=True)
                if ok:
                    break
            if ok:
                familiar+=current
                break
        if not ok:
            diagnosis=evaluate(learner.net,current,dest/"train-diagnosis",w)
            save(root/"result.json",dict(eligible=False,failed_stage=s,covered=n,blocks=number,
                 directory=dest.name,stage=info,training_diagnosis=diagnosis))
            return
    dev=evaluate(learner.net,assess_rows("dev"),root/"dev",w)
    save(root/"result.json",dict(eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
        blocks=number,weights=w.relative_to(HERE).as_posix(),sha256=digest(w)))


if __name__=="__main__":
    main()
