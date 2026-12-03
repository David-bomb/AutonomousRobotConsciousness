"""Descriptive FF-S. All inputs are phase outputs already written by this experiment."""
from collections import Counter,defaultdict
import numpy as np
from common60 import DEV,G,HERE,MOVES,ROOT,RUN,read,rows,save,sha
from runs60 import dataset


def teacher_summary(records):
    import gzip,json
    by=defaultdict(Counter);arms={};total=Counter();causes=defaultdict(list)
    for folder,r in records:
        counts=dict(maps=1,success=r["success"],fail=1-r["success"],single=int(r["single"]),
            double=int(r["double"]),unrescued=int(not (r["success"] or r["single"] or r["double"])),
            only_hits=int(r["only_hits"]),first_branches=r["trials1"],second_branches=r["trials2"])
        by[r["family"]].update(counts);total.update(counts)
        if not r["success"]:
            with gzip.open(folder/r["name"]/"branches.json.gz","rt",encoding="utf-8") as file:raw=json.load(file)
            fatal=raw["fatal"];x,y,fuel,health,t=fatal["state"]
            reversed_first=0;second_delay=[]
            for branch in raw["branches"]:
                line=branch["trip"]["moves"]
                if t+1<len(line):
                    dx,dy=MOVES[branch["first"]].value;next_move=MOVES[int(line[t+1])].value
                    reversed_first+=next_move==(-dx,-dy)
                if branch["boundary"] is not None:second_delay.append(branch["boundary"]["t"]-t)
            causes[r["family"]].append(dict(name=r["name"],position=[x,y],fuel=fuel,health=health,
                fatal_command=t+1,lag_to_terminal=r["steps"]-t-1,terminal=r["status"],original=fatal["chosen"],
                live_alternatives=fatal["legal_live"],single=r["single"],double=r["double"],
                returned_next_command=reversed_first,second_boundary_delay=second_delay))
    for arm in ("focus","uniform"):
        counter=Counter();seen=defaultdict(list);positive_maps=set()
        negative_views=set();positive_views=set()
        for folder,r in records:
            for a in r["examples"][arm]["evidence"]:
                m=np.array(a["legal"]);q=np.array(a["options"]);target=a["target"];v=a["view_sha"]
                live=(q>0)&m;counter["examples"]+=1
                counter["multi_legal"]+=int(m.sum()>1);counter["multi_live_legal"]+=int(live.sum()>1)
                counter["has_rejected_legal"]+=bool((m&~live).any())
                counter["all_legal_viable"]+=bool((live==m).all())
                counter["G05_dead"]+=int(q[a["base"]]<0)
                if target:
                    positive_maps.add(r["name"]);positive_views.add(v);counter["positive"]+=1
                else:
                    negative_views.add(v);counter["negative"]+=1
                actions=set(target or [a["base"]]);seen[v].append(actions)
        unavoidable=0;aliased=0;ambiguous_groups=0
        for seq in seen.values():
            if len(seq)<2:continue
            aliased+=1;freq=Counter(j for row in seq for j in row)
            mistakes=len(seq)-max(freq.values())
            ambiguous_groups+=mistakes>0;unavoidable+=mistakes
        arms[arm]=dict(counts=counter,unique_views=len(seen),unique_positive_maps=len(positive_maps),
            unique_negative_views=len(negative_views),unique_positive_views=len(positive_views),
            repeated_groups=aliased,incompatible_groups=ambiguous_groups,min_wrong_trials=unavoidable)
    return dict(total=total,by_family=by,arms=arms,fatal_cases=causes)


def freeze():
    paths=[DEV,RUN/"FF-RT/frozen.pt",RUN/"FF-F/ppo.jsonl",HERE/"policy_impl.py",HERE/"replay_dev.py",
           ROOT/"results/E-0042/policy_impl.py",ROOT/"results/E-0032/policy_impl.py",
           G/"runs/dagger-frozen.pt",G/"guarded/policy_impl.py",G/"guarded/direction_base.py",G/"guarded/route_base.py",
           ROOT/"results/E-0032/runs/Z01T/update-3000.pt",ROOT/"results/E-0018/policy.py"]
    paths += [ROOT/"maze"/(name+".py") for name in ("environment","grid","levels","interface","memory")]
    return dict(weights="runs/FF-RT/frozen.pt",dev_reference="runs/FF-F/ppo.jsonl",
        code_and_data={p.relative_to(ROOT).as_posix():sha(p) for p in paths},score=read(RUN/"FF-F/result.json")["ppo"]["score"])


def dev_detail():
    base={r["name"]:r for r in rows(RUN/"FF00/episodes.jsonl")}
    paths={arm:RUN/(("FF-F/" if arm=="ppo" else "FF-D/")+arm+".jsonl") for arm in ("focus","uniform","ppo")}
    output={}
    for arm,path in paths.items():
        counts=defaultdict(Counter);changed=[]
        for r in rows(path):
            root=base[r["name"]];c=counts[r["family"]];c["n"]+=1
            c["base_success"]+=root["success"];c["success"]+=r["success"]
            c["gain"]+=r["success"]>root["success"];c["loss"]+=root["success"]>r["success"]
            c["changed_original_success"]+=bool(root["success"] and r["changes"])
            c[r["status"]]+=1
            if r["changes"]:
                t=r["first_change"]
                assert root["moves"][:t]==r["moves"][:t] and root["moves"][t]!=r["moves"][t]
                changed.append(dict(name=r["name"],t=t,base=int(root["moves"][t]),alternative=int(r["moves"][t]),
                    old_status=root["status"],new_status=r["status"],changes=r["changes"],refuels=r["refuels"],repairs=r["repairs"]))
        output[arm]=dict(by_family=counts,changes=changed)
    return output


if __name__=="__main__":
    out=RUN/"FF-S";out.mkdir(exist_ok=False)
    save(out/"teacher.json",teacher_summary(dataset()))
    save(out/"dev-detail.json",dev_detail())
    save(HERE/"handoff-manifest.json",freeze())
    save(out/"phase-results.json",{tag:read(RUN/tag/"result.json") for tag in
         "FF00 FF-P FF-A FF-EX FF-IP FF-IT FF-C FF-D FF-RP FF-RT FF-F".split()})
