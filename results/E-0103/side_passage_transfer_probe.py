"""Помогает ли команда, выбранная на узкой карте, физически завершить исходный лабиринт."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from observed_side_passages import OUT as BANK
from orientation37_transfer import PARENT
from protocol import HERE,course,digest,read
from side_passage_first_choice import OUT as FIRST
from teacher_fork_probe import drive
from train_policy_drift import network

OUT=HERE/"side-passage-transfer-probe"
SPANS=(1,2,4,8,"tape")


def at_choice(row,narrow):
    a,b=[course.CourseRide(v["row"]) for v in (row,narrow)]
    for i,(x,y) in enumerate(zip(row["greedy"]["commands"],narrow["greedy"]["commands"])):
        if x!=y:
            return i,a
        ends=[env.step(int(x))[1] for env in (a,b)]
        if a.env.position!=b.env.position or ends[0]!=ends[1]:
            break
    return None,None


def main():
    torch.set_num_threads(1)
    base=read(BANK/"result.json")
    fixed=read(BANK/"width-pairs.json")["pairs"]
    first=read(FIRST/"result.json")
    spec=dict(code=digest(Path(__file__)),tasks=digest(BANK/"result.json"),paired=digest(BANK/"width-pairs.json"),
              attribution=digest(FIRST/"result.json"),source=digest(PARENT/"weights.pt"),spans=SPANS,
              design="For each of 240 training and 19 separately held maps compare the recorded native and tight "
              "rides of the same single actor. At their first differing action after a fully matching physical "
              "prefix, restore the actual native simulator; copy one, two, four, eight, or the remaining commands "
              "of its recorded narrow ride, then immediately return control to the unchanged greedy net on the "
              "real original map. Re-drive unforced baseline from the same prefix including true resources. Record "
              "EVERY native outcome including damage on previously successful natural maps, the cost, and the "
              "subgroup with constant feasible length in the course. No hybrid observation, oracle, online actor "
              "switch or modification of development evaluation. Explore more actual training parents only if "
              "the one-command substitution alone rescues >=8 original failures in >=3 families and at least five "
              "of these have the constant-reward cohort, or if a <=8-command substitution rescues >=15 original "
              "failures in >=4 families. No tuning on the seven held parents.")
    course.register(OUT/"registration.json",spec)
    net=network(PARENT/"weights.pt")
    result={}
    for split,s in base["scores"].items():
        counts=defaultdict(Counter)
        one=Counter()
        eight=Counter()
        files={}
        for tid,sha in s["cases"].items():
            if (HERE/"verified-target.json").exists():
                return
            src=BANK/split/(tid+".json")
            assert digest(src)==sha
            d=read(src)
            if d["collision"]:
                continue
            a,b=(d["levels"][k] for k in ("native","tight"))
            f=OUT/split/(tid+".json")
            if not f.exists():
                i,env=at_choice(a,b)
                alternatives={}
                cache={}
                if i is not None:
                    check=drive(net,deepcopy(env),cache)[1]
                    assert check==a["greedy"]
                    tape=b["greedy"]["commands"][i:]
                    for n in SPANS:
                        cand=deepcopy(env)
                        ended=False
                        for cmd in tape[:len(tape) if n=="tape" else n]:
                            ended=cand.step(int(cmd))[1]
                            if ended:
                                break
                        after=cand.record() if ended else drive(net,cand,cache)[1]
                        assert after["name"]==a["row"]["name"] and after["commands"][:i]==a["greedy"]["commands"][:i]
                        alternatives[str(n)]=after
                course.register(f,dict(parent=tid,step=i,source=sha,alternatives=alternatives))
            c=read(f)
            files[tid]=digest(f)
            fixed_parent=tid in fixed[split]
            if fixed_parent:
                original=first["cases"][split][tid]
                assert (c["step"] is not None)==(original["kind"]=="command")
                if c["step"] is not None:
                    assert c["step"]+1==original["step"]
            orig=a["greedy"]["success"]
            tight=b["greedy"]["success"]
            group=("both" if orig else "tight-only") if tight else ("native-only" if orig else "neither")
            mapped=c["alternatives"]
            for label in ["all",group]+(["constant", "constant-"+group] if fixed_parent else []):
                stats=counts[label]
                stats.update(maps=1,shared_choice=c["step"] is not None,original=orig,narrow=tight)
                for n in SPANS:
                    k=str(n)
                    won=mapped[k]["success"] if mapped else orig
                    stats["won-"+k]+=won
                    stats["gained-"+k]+=won and not orig
                    stats["lost-"+k]+=orig and not won
                    stats["physical-"+k]+=mapped[k]["steps"]-c["step"] if mapped else 0
                stats["ever-through-eight"]+=bool(not orig and mapped and any(mapped[str(n)]["success"] for n in SPANS[:-1]))
            family=a["row"]["family"]
            if mapped and not orig:
                if mapped["1"]["success"]:
                    one[family]+=1
                if any(mapped[str(n)]["success"] for n in SPANS[:-1]):
                    eight[family]+=1
        result[split]=dict(counts=counts,one=one,through_eight=eight,cases=files)
        print("Actual native transfer of narrower choices",split,counts["all"]["gained-1"],counts["all"]["lost-1"],
              counts["constant"]["gained-1"],counts["all"]["ever-through-eight"],dict(eight),flush=True)
    t=result["train"]
    eligible=(sum(t["one"].values())>=8 and len(t["one"])>=3 and t["counts"]["constant"]["gained-1"]>=5
              or sum(t["through_eight"].values())>=15 and len(t["through_eight"])>=4)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),splits=result,expand=eligible))


if __name__=="__main__":
    main()
