"""Descriptive analysis of already recorded E18-dev commands; no environment."""
from collections import Counter
import numpy as np
from common87 import RUN,read,rows,write,output
from policy_impl import OFFSETS


def repeated_suffix(actions):
    for period in (2,3,4,5,6,7,8):
        if len(actions)<3*period:
            continue
        chunk=actions[-period:]
        if actions[-3*period:]==chunk*3 and np.all(OFFSETS[[int(a) for a in chunk]].sum(0)==0):
            return period
    return 0


def main():
    out=output("F87-X")
    answers={}
    for tag in ("init","A","B","RL"):
        cases=rows(RUN/"F87-E"/(tag+".jsonl"))
        details=[]
        for r in cases:
            if r["success"]:continue
            details.append(dict(name=r["name"],status=r["status"],family=r["family"],
                                period=repeated_suffix(r["moves"]),refuels=r["refuels"],repairs=r["repairs"]))
        counts=dict(failures=len(details),repeated_suffix=sum(bool(r["period"]) for r in details),
            empty_without_refuel=sum(r["status"]=="EMPTY" and r["refuels"]==0 for r in details),
            broken_without_repair=sum(r["status"]=="BROKEN" and r["repairs"]==0 for r in details))
        answers[tag]=dict(**counts,details=details,periods=dict(Counter(r["period"] for r in details)))
    write(out/"result.json",answers)


if __name__=="__main__":
    main()
