"""Rank each registered family by paired physical train finishes and freeze the finalists."""
import argparse
import json
from prepare_wave3 import HERE,SURVEY,digest,encode,put

FAMILIES={"opening":("opening",80),"paired":("paired-actor",80),"switch":("physical-switch",80),"grammar":("path-grammar",60)}


def totals(family,split,count):
    return version_totals(FAMILIES[family][0],split,count)


def version_totals(version,split,count):
    folder=SURVEY/"action-search"/version/split;out={}
    for path in folder.glob(f"scores-{count}-*.json"):
        for raw,row in json.loads(path.read_bytes()).items():
            i=int(raw)
            if i in out:assert out[i]==row
            traj=[json.loads(p.read_bytes()) for p in folder.glob(f"*.{i}.json")]
            assert len({t["geometry"] for t in traj})==count
            assert sum(t["outcome"]=="SUCCESS" for t in traj)==row["wins"]
            out[i]=row
    return out


def shortlist(family):
    n=FAMILIES[family][1];scores=totals(family,"fit",n)
    required={"opening":13,"paired":13,"switch":9,"grammar":13}[family]
    if len(scores)!=required:raise ValueError(f"Fit incomplete: {family}")
    permitted=[i for i,r in scores.items() if i!=0 and r["wins"]>=scores[0]["wins"]-1]
    return [0]+sorted(permitted,key=lambda i:(-scores[i]["wins"],i))[:3]


def main():
    eligible=[];table={};params={};files={}
    for order,(family,(version,count)) in enumerate(FAMILIES.items()):
        fit=totals(family,"fit",count);chosen=shortlist(family)
        pick=totals(family,"pick",100)
        if not all(i in pick for i in chosen):raise ValueError(f"Pick incomplete: {family}")
        assert pick[0]["wins"]==87
        ranking=[(pick[i]["wins"],fit[i]["wins"]-fit[0]["wins"],-order,-i,family,i) for i in chosen[1:] if pick[i]["wins"]>=86]
        table[family]={str(i):[fit[i]["wins"],pick[i]["wins"]] for i in chosen}
        if ranking:
            item=max(ranking);eligible.append(item);params[family]=pick[item[-1]]["parameters"]
    winners=[[r[-2],r[-1]] for r in sorted(eligible,reverse=True)[:2]]
    for pair in winners:
        family=pair[0]
        for f in {"opening":["opening_model.py","opening.pt","directional.py","goal_model.py","goal_data.dll"],
                  "paired":["counterfactual_actor.py","vector_policy.py","paired-actor.pt","branch-actor.pt","goal_model.py","directional.py"],
                  "switch":["physical_switch.py","physical-switch.pt","vector-actor.pt","branch-actor.pt","identity_model.py","identity.pt"],
                  "grammar":["grammar_policy.py","grammar.dll","grammar.bin"]}[family]+["composed.py","rescue_model.py"]:
            files["survey/"+f]=digest(SURVEY/f)
    spec=dict(candidates=winners,files=files,parameters=params,selection=table,rule=digest(HERE/"wave6-plan.json"),
              heldout=digest(HERE/"fresh-development.json"))
    put(HERE/"wave6-candidates.json",encode(spec));print(winners,table)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--pick-ids",choices=list(FAMILIES));args=ap.parse_args()
    if args.pick_ids:print(",".join(map(str,shortlist(args.pick_ids))))
    else:main()
