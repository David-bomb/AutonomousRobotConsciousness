"""Первая разница между фактическими решениями на учебной геометрии, без подмены действий."""
from collections import Counter,defaultdict
from pathlib import Path
from frontier_data import FOLDER
from policy_impl import MOVES
from protocol import HERE,course,read,digest
from maze.grid import destination
from native_loss_order import SOURCE, LEADER

OUT=HERE/"decision-difference"
def classify(v,move):
    dx,dy=MOVES[move].value
    if destination(v.window,(1,1),MOVES[move]) is None:return ["bump"]
    visible=v.window[dy+1][dx+1]
    result=["allowed"]
    if visible in "FR":result.append("service")
    if visible=="B":result.append("goal")
    x,y=v.position
    if move>=4:result.append("diagonal")
    if v.moved:
        vx,vy=v.last_move.value
        result.append("forward" if (vx,vy)==(dx,dy) else "back" if (vx,vy)==(-dx,-dy) else "turn")
    elif v.moved is None:result.append("start")
    else:result.append("after_hit")
    if dx*v.dx+dy*v.dy>0:result.append("towards")
    elif dx*v.dx+dy*v.dy<0:result.append("away")
    else:result.append("across")
    u=0
    for ry in range(y+dy-1,y+dy+2):
        for rx in range(x+dx-1,x+dx+2):
            if 0<=ry<len(v.memory) and 0<=rx<len(v.memory[0]) and v.memory[ry][rx]=="?":u+=1
    if u:result.append("unseen")
    return result


def compare(sim,c,d):
    v=sim.view()
    options=[i for i,a in enumerate(MOVES) if destination(v.window,(1,1),a) is not None]
    counts=Counter(n=1)
    if not sim.services:counts["before"]=1
    if any("service" in classify(v,a) for a in options):counts["near"]=1
    counts["degree"+str(min(len(options),4))]=1
    for k,m in (("actor",c),("other",d)):
        counts.update(k+"_"+s for s in classify(v,int(m)))
    return counts


def main():
    source=read(SOURCE/"result.json")
    assert digest(LEADER/"weights.pt")==read(SOURCE/"registration.json")["weights"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(LEADER/"weights.pt"),
        source=digest(SOURCE/"result.json"),train=digest(FOLDER/"train.json"),positive=digest(HERE/"turn-decisions/result.json"),
        new=digest(HERE/"service-followup/diagonal-diagonal-warm/result.json"),
        diagnostic="Only after decisions. Examine first different command after the same prefix on native train, stratify by actual success. No reachability or path labels."))
    warm=HERE/"service-followup/diagonal-diagonal-warm"
    other={}
    for file,h in read(warm/"result.json")["files"].items():
        assert digest(warm/file)==h
        for ride in read(warm/file):other[ride["name"]]=ride
    assert len(other)==960
    detail={}
    stats=defaultdict(Counter)
    pairs=defaultdict(Counter)
    positive=read(HERE/"service-diagonal/traces.json")
    for x in read(FOLDER/"train.json")["native"]:
        tid=x["task_id"]
        path=SOURCE/"cases"/(tid+".json")
        assert "train" in x["name"] and source["cases"][tid]==digest(path)
        case=read(path)["base"]
        options={"diag":other[x["name"]]}
        if tid in positive:
            options["raw"]=dict(success=1,commands=read(HERE/"turn-decisions/cases"/(tid+".json"))["commands"])
        for k,r in options.items():
            label=f'{k}-{case["success"]}{r["success"]}'
            pairs[label][x["family"]]+=1
            if r["commands"]==case["commands"]:
                assert case["success"]==r["success"]
                stats[label]["same"]+=1
                continue
            sim=course.CourseRide(x)
            for i,(c,d) in enumerate(zip(case["commands"],r["commands"])):
                if c!=d:break
                assert not sim.step(int(c))[1]
            assert c!=d
            info=compare(sim,c,d)
            detail.setdefault(tid,{})[k]=dict(index=i,actor=int(c),other=int(d),label=label,observations=sorted(info))
            stats[label].update(info)
            stats[label+"-"+x["family"]].update(info)
            if k=="raw":
                for j,a in enumerate(r["commands"][i:],i):
                    assert sim.step(int(a))[1]==(j+1==len(r["commands"]))
                assert sim.record()["success"]
    assert sum(sum(c.values()) for c in pairs.values())==960+655
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),pairs=pairs,stats=stats,cases=detail))
    for k in sorted(pairs):print(k,dict(pairs[k]),dict(stats[k]),flush=True)


if __name__=="__main__":main()
