"""Пересчитать результаты передачи управления на отложенных задачах по лентам."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
SRC=HERE/"release-curriculum"
OUT=HERE/"release-tapes-audit"


def read(f):return json.loads(f.read_bytes())
def sha(f):return sha256(f.read_bytes()).hexdigest()


def inspect(point,cases,held):
    d=HERE/"runs"/f"grpo-g4-{point['origin']}-s{point['seed']}-early-release-{point['arm']}"
    f=d/str(point["budget"])
    h=read(f/"held-release.json")
    assert set(h["tapes"])==held and len(held)==h["n"]==23
    assert point["weights"]==h["weights"]==sha(f/"weights.pt")
    counts=Counter()
    details={}
    for task,tests in h["tapes"].items():
        ref=cases[task]["prefix"]
        k=len(ref)
        a,b,c=[tests[t]["record"] for t in ("native","before","after")]
        assert a["name"]==b["name"]==c["name"]
        assert b["commands"].startswith(ref[:-1]) and c["commands"].startswith(ref)
        assert all(t["steps"]==len(t["commands"]) and bool(t["success"])==(t["status"]=="SUCCESS") for t in [a,b,c])
        prefix=a["commands"].startswith(ref[:-1])
        used=a["commands"].startswith(ref)
        picked=b["commands"].startswith(ref)
        if prefix: assert a==b
        if picked: assert b==c
        case=dict(reached=prefix,used=used,forced_before_picked=picked,native=a["success"],before=b["success"],
                  after=c["success"],native_alternate=a["success"] and not used,
                  before_alternate=b["success"] and not picked,native_bumps=a["bumps"])
        counts.update(case)
        details[task]=case
    for k in ("native","before","after"): assert counts[k]==point["reserved"][k]==h["counts"][k]
    training=Counter()
    visits=set()
    levels={}
    for i,line in enumerate((d/"groups.jsonl").read_text(encoding="utf-8").splitlines(),1):
        g=json.loads(line)
        t=g["task"]
        assert t not in held and g["group"]==i
        assert len(g["rides"])==4 and g["wins"]==sum(z["success"]for z in g["rides"])
        k=0
        if g["kind"].startswith("release-"):
            arm=point["arm"]
            k=int(g["kind"].split("-")[1])
            seq=cases[t]["levels"]
            expected=0 if arm=="native" else seq[0 if arm=="after" else levels.get(t,1) if arm=="fade" else 1]
            assert k==expected
            p=cases[t]["prefix"][:k]
            assert all(y["commands"].startswith(p) and len(y["commands"])>k for y in g["rides"])
            training.update(targeted=1,repeats=t in visits,earlier=arm=="fade" and k<seq[1],later=arm=="fade" and k>seq[1])
            visits.add(t)
            levels[t]=min(len(seq)-1,max(0,levels.get(t,1)+int(g["wins"]>=3)-int(g["wins"]==0)))
        values=[z["actual_return"] for z in g["rides"]]
        training.update(groups=1,wins=g["wins"],trips=4,physical=sum(v["steps"]for v in g["rides"]),
                        replayed=k*4,varying=g["varying"],mixed=0<g["wins"]<4,total_reward=sum(values))
        if i==point["groups"]:break
    for k in ("groups","physical","replayed"):assert training[k]==point[k]
    training["mean_reward"]=training["total_reward"]/training["trips"]
    return dict(folder=f.relative_to(HERE).as_posix(),tape=sha(f/"held-release.json"),counts=counts,training=training,cases=details)


def main():
    source=read(SRC/"complete.json")
    assert source["registration"]==sha(SRC/"registration.json")
    assert read(SRC/"registration.json")["tasks"]==sha(SRC/"tasks.json")
    t=read(SRC/"tasks.json")
    pairs={}
    for p in source["points"]:
        key=f"{p['origin']}-{p['arm']}-{p['seed']}-{p['budget']}"
        checks=inspect(p,t["cases"],set(t["held"]))
        pairs[key]=checks
        z=checks["counts"]
        print(key,p["dev"],p["stage"],*(z[k] for k in ("reached","used","forced_before_picked","native","before","after","native_alternate","before_alternate")))
    result=dict(source=sha(SRC/"complete.json"),tasks=sha(SRC/"tasks.json"),code=sha(Path(__file__)),pairs=pairs)
    OUT.mkdir(exist_ok=True)
    file=OUT/"result.json"
    if not file.exists():
        with file.open("x",encoding="utf-8")as f:json.dump(result,f,indent=2)
    assert read(file)==result


if __name__=="__main__":main()
