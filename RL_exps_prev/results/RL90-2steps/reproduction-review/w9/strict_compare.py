"""Compare the fixed-threshold diagnostic with old W9 and the independently selected new learner."""
from pathlib import Path
import json
from backup import RL
from context import RUN
from compare import score_difference
from stage import write,sha


def paired(target,reference):
    def episodes(folder):
        return {(r["split"],r["id"]):r for r in json.loads((folder/"episodes.json").read_bytes())}
    actual,other=episodes(target),episodes(reference)
    if actual.keys()!=other.keys() or len(actual)!=400:
        raise ValueError(reference)
    details=[]
    totals={}
    for (b,ident), n in actual.items():
        o=other[b,ident]
        if n["geometry"]!=o["geometry"]:
            raise ValueError(ident)
        p=target/b/(ident+".jsonl.gz")
        q=reference/b/(ident+".jsonl.gz")
        delta=score_difference(p,q)
        nr,orr=n["final"]["outcome"]=="SUCCESS",o["final"]["outcome"]=="SUCCESS"
        actions_equal=n["actions_sha256"]==o["actions_sha256"]
        details.append(dict(split=b,id=ident,geometry=n["geometry"],new=n["final"],reference=o["final"],
                            identical_actions=actions_equal,new_sha256=sha(p),reference_sha256=sha(q),**delta))
        row=totals.setdefault(b,dict(total=0,new=0,reference=0,rescued=0,lost=0,changed_actions=0,
                                     changed_scores_at_same_observation=0))
        row["total"]+=1
        row["new"]+=int(nr)
        row["reference"]+=int(orr)
        row["rescued"]+=int(nr and not orr)
        row["lost"]+=int(orr and not nr)
        row["changed_actions"]+=int(not actions_equal)
        row["changed_scores_at_same_observation"]+=delta["changed_scores_at_same_observation"]
    return totals,details


def main():
    dest=RUN/"fixed-strict"
    strict=dest/"new-control"
    winner=json.loads((RUN/"new-selection/wave9-decision.json").read_bytes())["promoted"]
    main_first=(RUN/"new-control" if winner=="first" else RUN/"new-control-first")
    references={"archived-first":RL/"wave9-control","retrained-first-selected-threshold":main_first}
    if winner=="combined":
        references["selected-combined"]=RUN/"new-control"
    result={}
    for name,ref in references.items():
        summary,records=paired(strict,ref)
        path=dest/(name+"-score-tapes.json")
        write(path,records)
        result[name]=dict(banks=summary,tapes_sha256=sha(path))
    write(dest/"comparison.json",result)


if __name__=="__main__":
    main()
