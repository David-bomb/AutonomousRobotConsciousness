"""Сверка трёх наборов финишей и роли первого хода. Только готовые записи dev."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE="runs/grpo-g4-turntune48-eachnativefull-16-s95002-elite-transfer/1024"
TEACHER="skillorder48/localreverse/128"
PHASE=HERE/"startdelta49"
COHORT=HERE/"service-followup/dev-49-through-215.json"
PROOF=HERE/"service-followup/audit/phase-215.json"
TYPE=HERE/"service-analysis-20261213/definitions.json"
OUT=HERE/"service-followup/start215.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rides(tag):
    root=HERE/tag
    rows=read(root/"dev/rides.json")
    s=read(root/"summary.json")
    assert len(rows)==len({t["name"] for t in rows})==100
    assert sum(t["success"]for t in rows)==s["dev"]
    assert s["weights"]==digest(root/"weights.pt")
    if s["dev"]==49 and tag.startswith("runs/"):
        confirmation=read(root/"dev-native-cpu-replay.json")
        assert confirmation["tape"]==digest(root/"dev/rides.json") and confirmation["weights"]==s["weights"]
        assert confirmation["all_records_equal"] and confirmation["commands"]==sum(t["steps"] for t in rows)
    return {t["name"]:t for t in rows}


def wins(b):
    return {k for k,v in b.items() if v["success"]}


def summary(a,b,groups):
    yes=wins(b)
    assert a.keys()==b.keys()
    diff=[k for k in a if b[k]["commands"]!=a[k]["commands"]]
    started=[k for k in diff if b[k]["commands"][0]!=a[k]["commands"][0]]
    return dict(total=len(yes),plus=sorted(yes-wins(a)),minus=sorted(wins(a)-yes),
        first=len(started),same_initial_other_path=sorted(set(diff)-set(started)),changed=len(diff),
        types=dict(Counter(groups[k]["kind"]for k in yes)),commands=sum(t["steps"]for t in b.values()),
        won_commands=sum(b[k]["steps"]for k in yes),limit=sum(t["status"]=="LIMIT"for t in b.values()))


def brief(rows,k):
    t=rows[k]
    return dict(first=int(t["commands"][0]),steps=t["steps"],outcome=t["status"],visits=t["services"])


def main():
    data=read(PHASE/"complete.json")
    assert data["registration"]==digest(PHASE/"registration.json")
    ref=rides(BASE)
    teacher=rides(TEACHER)
    p=read(PHASE/"nominations.json")
    metrics=read(PROOF)
    groups=read(TYPE)["maps"]
    full=read(COHORT)
    assert full["last"]==215 and full["snapshots"]==452 and full["success_sets"]==3
    assert ref.keys()==groups.keys()
    after={}
    common={}
    for v in p["points"]:
        tag=f'startdelta49/{v["arm"]}/0'
        common[tag]=rides(tag)
        assert v["dev"]==len(wins(common[tag]))
    assert common["startdelta49/direct/0"]==ref
    for v in data["outcomes"]+data["repeat"]:
        tag=f'runs/grpo-g4-{v["origin"]}-s{v["seed"]}-elite-transfer/{v["budget"]}'
        root=HERE/tag
        assert metrics["points"][tag]["tapes"]["dev"]==digest(root/"dev/rides.json")
        assert metrics["points"][tag]["weights"]==v["weights"]==digest(root/"weights.pt")
        b=rides(tag)
        prior=f'startdelta49/{p["nominees"][v["origin"]]["arm"]}/0'
        assert read(root/"summary.json")["config"]["source_weights"]==digest(HERE/prior/"weights.pt")
        common[tag]=b
        after[tag]=prior
    assert len(common)==52 and len(after)==35
    table={}
    for tag,b in common.items():
        rec=summary(ref,b,groups)
        rec["teacher_overlap"]=sorted(wins(b)&(wins(teacher)-wins(ref)))
        rec["source"]=digest(HERE/tag/"dev/rides.json")
        if tag in after:rec["vs_prepare"]=summary(common[after[tag]],b,groups)
        table[tag]=rec
    new=[tag for tag in after if table[tag]["total"]==49 and table[tag]["plus"]]
    assert len(new)==3
    changed=sorted(set.union(*(wins(common[t])^wins(ref) for t in new)))
    assert len(changed)==4
    local="runs/grpo-g4-startdelta49-local100-0-s95002-elite-transfer/4096"
    a=common["startdelta49/local100/0"]
    b=common[local]
    back=sorted(wins(b)-wins(a))
    assert len(back)==1 and not wins(a)-wins(b)
    asserts={k:dict(group=groups[k],original=brief(ref,k),teacher=brief(teacher,k),
        before=brief(a,k),after=brief(b,k),partial=brief(common["runs/grpo-g4-startdelta49-local75-0-s95002-elite-transfer/4096"],k))for k in changed+back}
    sets=Counter(v["set_hash"]for v in full["samples"])
    assert sorted(sets.values())==[1,2,449]
    result=dict(tool=digest(Path(__file__)),registration=data["registration"],phase=digest(PHASE/"complete.json"),
        audit=digest(PROOF),cohort=digest(COHORT),groups=digest(TYPE),parent=BASE,teacher=TEACHER,
        source=digest(HERE/BASE/"dev/rides.json"),donor=digest(HERE/TEACHER/"dev/rides.json"),
        changed=changed,restored=back,different_sets=new,frequency=sets,examples=asserts,table=table)
    if OUT.exists():assert read(OUT)==result
    else:
        with OUT.open("x",encoding="utf-8",newline="\n") as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write("\n")
    for tag in new:print(tag,table[tag]["first"],table[tag]["changed"],table[tag]["types"],table[tag]["vs_prepare"]["first"],table[tag]["vs_prepare"]["changed"])
    print("changed later on identical first",Counter(len(v["same_initial_other_path"])for v in table.values()))


if __name__=="__main__":
    main()
