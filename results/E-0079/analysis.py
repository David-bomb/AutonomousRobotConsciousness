"""Summaries from registered full physical tapes, without running a policy."""
from collections import Counter
import json
from pathlib import Path

RUN=Path(__file__).resolve().parent/"runs"


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def read(p):
    return json.loads(p.read_bytes())


def keyed(records, key="id"):
    result = {r[key]:r for r in records}
    assert len(result)==len(records)
    return result


def group(raw,arm,phase):
    names = {r["name"] for r in raw if r["id"].startswith(arm+"-")}
    byid=keyed(raw)
    result = {}
    for name in sorted(names):
        a,b = [byid[f"{arm}-{i}-{name}"] for i in range(2)]
        one = byid.get(f"{arm}-router-{name}")
        tag = f'{a["success"]}{b["success"]}'
        r=dict(family=a["family"], A=a["success"], B=b["success"], union=max(a["success"],b["success"]),
               type=tag, same_tape=a["moves"]==b["moves"])
        if one:
            chosen=(a,b)[one["member"]]
            assert all(one[k]==chosen[k] for k in ("moves","status","steps","refuels","repairs"))
            r.update(member=one["member"], routed=one["success"], missed=r["union"]-one["success"])
        result[name]=r
    assert len(result)==100
    return result


def changes(before,after,var):
    assert set(before)==set(after)
    return {"gained":[n for n in before if before[n][var]<after[n][var]],
            "lost":[n for n in before if before[n][var]>after[n][var]]}


def summarize_train():
    k=read(RUN/"CP-P/pilot.json")["K"]
    trials, pairs, updates=[],[],[]
    for phase in ("CP-P","CP-T"):
        folder=RUN/phase
        begun=keyed(rows(folder/"calls.jsonl"))
        done=keyed(rows(folder/"episodes.jsonl"))
        assert set(begun)==set(done)
        trials.extend(done.values())
        pairs.extend(rows(folder/"pairs.jsonl"))
        updates.extend(rows(folder/"updates.jsonl"))
    assert len(keyed(trials))==32*k and len(pairs)==16*k and len(updates)==4*k
    byid=keyed(trials)
    assert all(len(r["moves"])==r["steps"] and r["success"]==(r["status"]=="SUCCESS") for r in trials)
    stat={arm:Counter() for arm in ("joint","own")}
    match={}
    for pair in pairs:
        u,j,arm=pair["batch"],pair["slot"],pair["arm"]
        A,B=[byid[f"{u:03}-{j}-{arm}-{i}"] for i in range(2)]
        assert A["name"]==B["name"]==pair["name"]
        assert match.setdefault((u,j),A["name"])==A["name"]
        outcomes=[A["success"],B["success"]]
        assert outcomes==pair["outcomes"]
        s=stat[arm]
        s.update(episodes=2,commands=A["steps"]+B["steps"],A_wins=outcomes[0],B_wins=outcomes[1],
                 union_wins=max(outcomes),both_wins=min(outcomes))
        for i in range(2):
            weight=(outcomes[i]-.5)*((1-outcomes[1-i]) if arm=="joint" else 1)
            assert weight==pair["weights"][i]
            s[f"member_{i}_decisions"]+=pair["decisions"][i]
            s[f"member_{i}_active_gradient_examples"]+=weight!=0 and pair["decisions"][i]>0
    return dict(batches=k, arms=stat, cuda_peak=max(r["peak"] for r in updates),
                positive_grad_steps=Counter(f'{r["arm"]}-{r["member"]}' for r in updates if r["grad_norm"]>0))


def main():
    initial_rows=rows(RUN/"CP00/episodes.jsonl")
    held_rows=rows(RUN/"CP-HELD/episodes.jsonl")
    before=group(initial_rows,"initial","CP00")
    original=keyed(initial_rows)
    held=keyed(held_rows)
    results={}
    for arm in ("joint","own"):
        r=group(held_rows,arm,"CP-HELD")
        results[arm]=r
    dev={a:keyed(rows(RUN/f"CP-DEV/{a}-routed.jsonl"),"name") for a in results}
    comparisons={"held_initial_to_"+a:changes(before,r,"union") for a,r in results.items()}
    for k in ("A","B","union","routed"):
        comparisons["held_own_to_joint_"+k]=changes(results["own"],results["joint"],k)
    comparisons["dev_own_to_joint"]=changes(dev["own"],dev["joint"],"success")
    lost_opportunities={a:[n for n,r in rr.items() if r["missed"]] for a,rr in results.items()}
    held_cells=Counter(r["type"]+"->"+results["joint"][n]["type"] for n,r in results["own"].items())
    physical={}
    for arm, field in results.items():
        physical[arm]={}
        for i,k in enumerate(("A","B")):
            shifts=changes(before,field,k)
            shifts["different_tapes"]=sum(original[f"initial-{i}-{n}"]["moves"]!=held[f"{arm}-{i}-{n}"]["moves"]
                                          for n in field)
            physical[arm][k]=shifts
    for arm, field in results.items():
        observed=sum(r["routed"] for r in field.values())
        best_constant=max(sum(r[k] for r in field.values()) for k in ("A","B"))
        match=sum(int(r["routed"]==r["union"]) for r in field.values() if r["A"]!=r["B"])
        physical[arm]["selection"]=dict(routed=observed, best_constant=best_constant,
                                       over_constant=observed-best_constant,
                                       correct_on_disagreements=match, disagreements=sum(r["A"]!=r["B"] for r in field.values()))
    metrics=dict(training=summarize_train(),comparisons=comparisons,lost_opportunities=lost_opportunities,
                 pair_type_transitions=held_cells,physical_member_changes=physical,held_per_map=results,held_initial=before)
    with (RUN/"analysis.json").open("x",encoding="utf-8") as f:
        json.dump(metrics,f,ensure_ascii=False,indent=2)


if __name__=="__main__":
    main()
