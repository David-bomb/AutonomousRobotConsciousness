"""Read the four already completed factorial outcomes on each registered T01-held map."""
from collections import Counter
from itertools import combinations
from audit_archive import RUN, read, rows, write

MODES=("PP","OP","PO","OO")


def main():
    episodes=rows(RUN/"AM-FACT-p/episodes.jsonl")+rows(RUN/"AM-FACT-t/episodes.jsonl")
    groups={}
    for e in episodes:
        entry=groups.setdefault(e["name"],{})
        assert e["mode"] not in entry and len(e["moves"])==e["steps"]
        entry[e["mode"]]=e
    assert len(episodes)==800 and len(groups)==200
    assert all(set(g)==set(MODES) for g in groups.values())
    registered=read(RUN/"AM-FACT-t/result.json")
    scores={m:sum(g[m]["success"] for g in groups.values()) for m in MODES}
    assert registered["scores"]==scores
    pairs={}
    for a,b in combinations(MODES,2):
        gained,lost=[],[]
        for n,g in groups.items():
            left,right=g[a],g[b]
            if left["success"]==right["success"]:
                continue
            t=next(i for i,(l,r) in enumerate(zip(left["moves"],right["moves"])) if l!=r)
            target=gained if right["success"] else lost
            target.append({"name":n,"first_different_step_1_based":t+1,"from":left["status"],"to":right["status"]})
        official=registered["contrasts"][a+"-"+b]
        assert {r["name"] for r in gained}==set(official["gained"])
        assert {r["name"] for r in lost}==set(official["lost"])
        pairs[a+"->"+b]={"gained":gained,"lost":lost}
    disagreements={m:{"differing_address_steps":sum(g[m]["address_disagreements"] for g in groups.values()),
                       "total_steps":sum(g[m]["steps"] for g in groups.values())} for m in MODES}
    write("AM-FACT-audit.json",dict(full_maps=200,full_episodes=800,pilot_replays=read(RUN/"AM-FACT-p/result.json")["public_replays"],
        scores=scores,interaction=scores["OO"]-scores["OP"]-scores["PO"]+scores["PP"], paired=pairs,
        disagreements=disagreements,OO_stops=Counter(g["OO"]["status"] for g in groups.values())))


if __name__=="__main__":
    main()
