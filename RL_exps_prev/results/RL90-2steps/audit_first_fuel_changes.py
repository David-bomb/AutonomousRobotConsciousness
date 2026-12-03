"""Explain all first action differences of the tight-fuel models on 80 physical training starts."""
from collections import Counter
import json

from audit_fuel_gradient import Board, Trip, goal_dist
from prepare_wave3 import ROOT, SURVEY, digest, encode, put


def main():
    source=ROOT/"results/E-0016/data/train.jsonl"
    inventory={r["name"]:r for r in map(json.loads,source.read_bytes().splitlines())}
    first_folder=SURVEY/"action-search/fuel-gradient/fit"
    names=sorted(p.name.removesuffix(".0.json") for p in first_folder.glob("*.0.json"))
    rows=[inventory[name] for name in names]
    assert len(rows)==80 and Counter(r["tier"] for r in rows)=={f"H{k}":20 for k in range(1,5)}
    result={}
    for family in ("fuel-gradient","walk-grammar"):
        folder=SURVEY/"action-search"/family/"fit"
        summary={k:Counter() for k in range(1,13)};records=[]
        for row in rows:
            b=Board(row);g=goal_dist(b)
            first=json.loads((folder/(row["name"]+".0.json")).read_bytes())
            assert first["geometry"]==row["geometry"]
            base=bytes.fromhex(first["actions"]);before=first["outcome"]=="SUCCESS"
            for k in range(1,13):
                obj=json.loads((folder/(row["name"]+f".{k}.json")).read_bytes())
                assert obj["geometry"]==row["geometry"]
                after=obj["outcome"]=="SUCCESS"
                seq=bytes.fromhex(obj["actions"]);counts=summary[k]
                counts["wins"]+=int(after);counts["gained"]+=int(after and not before);counts["lost"]+=int(before and not after)
                if seq==base:
                    assert after==before
                    continue
                t=next(i for i,(a,c) in enumerate(zip(base,seq)) if a!=c)
                trip=Trip(b)
                for move in base[:t]:trip.step(move)
                p=trip.p;d=b.lengths["F"];q0=b.table[p][base[t]];q1=b.table[p][seq[t]]
                signs=[d[q0]-d[p],d[q1]-d[p]]
                strict=(k-1)%4<2
                slack=trip.f-d[p]
                if strict:
                    assert g[p]>trip.f
                if strict and (k-1)%4==0:
                    assert slack==0
                    if before:assert signs[0]==-1
                    if after:assert signs[1]==-1
                    if signs[0]==-1 and signs[1]!=-1:assert not after
                key=f"{signs[0]}/{signs[1]}"
                counts["changed"]+=1;counts["first_"+key]+=1
                if before and not after:counts["lost_first_"+key]+=1
                if before and after:counts["kept_first_"+key]+=1
                if not before and after:counts["gain_first_"+key]+=1
                records.append(dict(index=row["name"],config=k,t=t,first=[base[t],seq[t]],deltas=signs,
                                    stocks=[trip.f,trip.h],true_exit=g[p],distance_f=d[p],before=before,after=after))
        result[family]=dict(configurations=summary,first_divergences=records)
    put(SURVEY/"first-fuel-changes.json",encode(dict(maps=len(rows),source=digest(source),families=result)))
    print({family:{k:dict(v["configurations"][k]) for k in (1,5,9)} for family,v in result.items()},flush=True)


if __name__=="__main__":
    main()
