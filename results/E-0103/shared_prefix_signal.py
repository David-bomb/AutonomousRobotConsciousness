"""Подтверждается ли преимущество действия на других поездках того же сборщика?"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from frontier_data import FOLDER
from protocol import HERE, course, digest, read

OUT=HERE/"shared-prefix-signal"


def select(records):
    choices=defaultdict(lambda:[defaultdict(list),defaultdict(list)])
    for i,r in enumerate(records):
        cmds=r["commands"]
        for j,c in enumerate(cmds[:9]):
            choices[cmds[:j]][i%2][c].append(r["actual_return"])
    for prefix,(fit,check) in sorted(choices.items(),key=lambda z:(len(z[0]),z[0])):
        eligible=sorted(k for k in fit if len(fit[k])>=2 and len(check[k])>=2)
        if len(eligible)<2: continue
        means={k:sum(fit[k])/len(fit[k]) for k in eligible}
        best=max(eligible,key=lambda k:means[k])
        worst=min(eligible,key=lambda k:means[k])
        if means[best]-means[worst]<.20: continue
        test=sum(check[best])/len(check[best])-sum(check[worst])/len(check[worst])
        return dict(prefix=prefix,best=int(best),worst=int(worst),fit_delta=means[best]-means[worst],test_delta=test,
                    fit={k:fit[k] for k in eligible},check={k:check[k] for k in eligible})
    return None


def main():
    frozen=HERE/"native-archive-256/result.json"
    spec=dict(code=digest(Path(__file__)),archive=digest(frozen),train=digest(FOLDER/"train.json"),max_prefix=8,
              design="Look only at released actual native training G>=8 groups. Deduplicate identical ordered ride sets within the same native task across donor branches and resume points. Split trajectories within each original frozen collector group by even/odd index. Match exact command prefixes from the identical original A, up to 8 actions. Choose the shortest then lexicographically first prefix where at least two actions each have >=2 observed returns in each half and the fit-half range >=.20. Pick max/min by fit-half mean only, lexicographic ties. Validate this preference on disjoint check-half completed rides using their recorded native terminal returns. At most one comparison per group. No lookup of held or dev trajectories. Test half is separate within training, not a held geometry.",
              gate="Open a training comparison only with >=100 unique (native parent, prefix) contexts across >=50 parents and five families, mean check-half delta >=.03 and more than 55% of nontied check-half comparisons favoring the fit-selected move. Report all ties, negative groups, distinct views, and family-balanced and map-balanced effects.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    cuts=read(frozen)["prefixes"]
    seen=set()
    stats=Counter()
    evidence=[]
    by_parent=defaultdict(list)
    by_family=defaultdict(list)
    for branch,s in sorted(cuts.items()):
        if (HERE/"verified-target.json").exists(): return
        h=sha256()
        with (HERE/"runs"/branch/"groups.jsonl").open("rb") as tape:
            for i in range(1,s["groups"]+1):
                line=tape.readline()
                h.update(line)
                g=json.loads(line)
                tid=g["task"]
                if tid not in tasks or len(g["rides"])<8: continue
                assert i==g["group"] and all(r["name"]==tasks[tid]["name"] for r in g["rides"])
                key=(tid,tuple(r["commands"] for r in g["rides"]))
                if key in seen:
                    stats["duplicate_groups"]+=1
                    continue
                seen.add(key)
                stats["unique_groups"]+=1
                if min(r["actual_return"] for r in g["rides"])+.2>max(r["actual_return"] for r in g["rides"]): continue
                stats["candidate_groups"]+=1
                c=select(g["rides"])
                if c is None: continue
                c.update(task=tid,branch=branch,group=i)
                evidence.append(c)
                d=c["test_delta"]
                stats["confirmed" if d>1e-8 else "reversed" if d< -1e-8 else "tied"]+=1
                by_parent[tid].append(d)
                by_family[tasks[tid]["family"]].append(d)
        assert h.hexdigest()==s["prefix"]
    views=set()
    contexts={(c["task"],c["prefix"]) for c in evidence}
    for tid,prefix in sorted(contexts):
        env=course.CourseRide(tasks[tid])
        for a in prefix: assert not env.step(int(a))[1]
        views.add(env.view())
    mean=lambda seq:sum(seq)/len(seq) if seq else 0.
    d=mean([c["test_delta"] for c in evidence])
    total=stats["confirmed"]+stats["reversed"]
    fraction=stats["confirmed"]/total if total else 0.
    gate=len(contexts)>=100 and len(by_parent)>=50 and len(by_family)>=5 and d>=.03 and fraction>.55
    result=dict(stats=stats,unique_contexts=len(contexts),public_views=len(views),parents=len(by_parent),families=len(by_family),
                groups=len(evidence),mean_check_delta=d,confirmed_among_nontied=fraction,map_balanced=mean([mean(x) for x in by_parent.values()]),
                family_balanced=mean([mean(x) for x in by_family.values()]),by_family={k:dict(n=len(v),delta=mean(v)) for k,v in by_family.items()},
                eligible=gate)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),**result,cases=evidence))
    print(result,flush=True)


if __name__=="__main__": main()
