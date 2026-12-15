import json
import numpy as np
from common import append,dump,level,model,read,RUN,start,subset,TRAIN
from episodes import drive
from policy_impl import Policy
from maze.levels import Level
from stocks import outcome,pmf,probability,sample,thresholds


def small(out):
    examples = [
        ("opposite","A.FRB","1111",[(100,100),(1,1),(2,1),(2,2),(3,3)],(2,2)),
        ("finish","A.B","11",[(100,100),(1,1),(2,1),(2,2),(3,3)],(2,1)),
        ("blocked","AF"+"."*15+"B","1"+"0"*100,[(100,100),(2,2)],None)]
    for label,row,moves,starts,want in examples:
        lev = Level.parse(f"{label}\n100 100\n{row}")
        rich = None
        for i,pair in enumerate(starts):
            r,_ = drive(out,f"synthetic-{label}-{i}",lev,stocks=pair,tape=moves)
            if rich is None:
                rich = r
            assert thresholds(rich)==want
            assert outcome(rich["events"],*pair,rich["status"])==(r["status"],r["steps"])
            assert r["moves"]==rich["moves"][:r["steps"]]
            assert (r["success"]==int(want is not None and all(x>=y for x,y in zip(pair,want))))
            if label=="blocked":
                assert r["refuels"]==1 and (r["status"],r["steps"])==(("EMPTY",101) if pair==(100,100) else ("BROKEN",4))


def main():
    out = start("ST69-CHECK")
    small(out)
    net = model()
    laws = read(RUN/"ST69-LAW/laws.jsonl")
    bank = subset(TRAIN,{r["name"] for r in laws})
    chosen = [r for f in sorted({r["family"] for r in laws}) for r in [s for s in laws if s["family"]==f][:2]]
    for i,rec in enumerate(chosen):
        lev = level(bank[rec["name"]])
        rich,_ = drive(out,f"check-{i}-rich",lev,actor=Policy(net),stocks=(100,100))
        th = thresholds(rich)
        p = probability(rec["laws"],th)
        bounds = [pmf(s) for s in rec["laws"]]
        brute = 0.
        for f in np.flatnonzero(bounds[0]):
            for h in np.flatnonzero(bounds[1]):
                won = outcome(rich["events"],int(f),int(h),rich["status"])[0]=="SUCCESS"
                if won:
                    brute += bounds[0][f]*bounds[1][h]
        assert abs(p-brute)<1e-10
        chosen_stocks = [(lev.fuel,lev.health),sample(rec["laws"],[69005,i])]
        if th is None:
            chosen_stocks.append((1,1))
        else:
            chosen_stocks.append(th)
            for j in range(2):
                if th[j]>1:
                    lo = list(th)
                    lo[j] -= 1
                    chosen_stocks.append(tuple(lo))
        for j,pair in enumerate(chosen_stocks):
            r,_ = drive(out,f"check-{i}-{j}",lev,stocks=pair,tape=rich["moves"])
            assert r["moves"]==rich["moves"][:r["steps"]]
            assert outcome(rich["events"],*pair,rich["status"])==(r["status"],r["steps"])
            assert r["success"]==int(th is not None and all(a>=b for a,b in zip(pair,th)))
        append(out/"cases.jsonl",dict(name=lev.title,rich=rich["status"],threshold=th,integrated=p,
                                     exhaustive=brute,starts=chosen_stocks))
    dump(out/"result.json",dict(train_maps=len(chosen),calls=len(read(out/"episodes.jsonl")),mismatches=0))


if __name__=="__main__":
    main()
