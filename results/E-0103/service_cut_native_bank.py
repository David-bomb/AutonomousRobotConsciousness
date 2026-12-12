"""Сверить новые исходные учебные финиши после закрытого банка на 680 геометриях."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path

from frontier_data import FOLDER
from protocol import HERE,course,digest,read

OUT=HERE/"service-cut-native-bank"


def main():
    if (HERE/"verified-target.json").exists(): return
    names=("native-archive-256/result.json","through-service-course/receipt.json","through-service-course-frozen-verification.json",
           "second-observed-reversal/result.json","observed-eight-actions/result.json","achieved-prefix-native/result.json",
           "achieved-prefix-release/result.json","service-specialists/result.json","service-source-transfer/screen.json")
    spec=dict(driver=digest(Path(__file__)),train=digest(FOLDER/"train.json"),sources={k:digest(HERE/k) for k in names},
              design="Begin with the immutable 680-map native training win bank. Add newly audited online groups up to "
              "the complete 345-snapshot service-course cutoff, the declared physical native retry/release tapes, all "
              "four measured service-specialist greedy train tapes and the newly measured training weight-mixture panels. "
              "Require exact native960 original geometry, A/B, resources, action tape and original terminal return. "
              "Choose shortest observed episode, then lexicographic commands. Re-drive each chosen episode in original physics. "
              "Track incremental coverage and shortening independently. Use the resulting fixed complement, irrespective of family, "
              "as the population for genuine new on-policy exploration; do not treat search coverage as a policy metric.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    by_name={r["name"]:t for t,r in tasks.items()}
    base=read(HERE/names[0])
    best={t:dict(record=v["record"],source="original680") for t,v in base["best"].items()}
    assert len(best)==680 and len(tasks)==len(by_name)==960
    attempts=defaultdict(Counter)
    def observe(t,r,src,loc):
        assert t in tasks and r["name"]==tasks[t]["name"] and r["shortest"]==tasks[t]["feasible_length"]
        attempts[src].update(checked=1,won=r["success"],commands=r["steps"])
        if not r["success"]: return
        assert r["status"]=="SUCCESS" and r["steps"]==len(r["commands"]) and .85-1e-8<=r["actual_return"]<=1
        if t not in best or (r["steps"],r["commands"])<(best[t]["record"]["steps"],best[t]["record"]["commands"]):
            best[t]=dict(record=r,source=src,locator=loc)
    limits={}
    for r in read(HERE/names[2])["results"]:
        k=r["branch"]
        if k not in limits or r["budget"]>limits[k]["budget"]: limits[k]=r
    sealed={}
    for k,p in sorted(limits.items()):
        root=HERE/"runs"/k
        s=read(root/str(p["budget"])/"summary.json")
        prev=base["prefixes"].get(k)
        end=s["groups"]
        old=prev["groups"] if prev else 0
        assert end>=old and s["weights"]==p["weights"]
        if end==old:
            sealed[k]=prev["prefix"]
            continue
        h=sha256()
        with (root/"groups.jsonl").open("rb") as file:
            for i in range(1,end+1):
                line=file.readline()
                h.update(line)
                if i==old: assert h.hexdigest()==prev["prefix"]
                if i<=old: continue
                g=json.loads(line)
                assert i==g["group"]
                if g["task"] in tasks:
                    for j,r in enumerate(g["rides"]): observe(g["task"],r,"online",[k,i,j])
        assert g["commands"]==s["commands"]
        sealed[k]=h.hexdigest()
    for k in names[3:6]:
        for t,v in read(HERE/k)["best"].items():
            observe(t,v.get("record",v),k,t)
    for t,sha in read(HERE/names[6])["files"].items():
        file=HERE/"achieved-prefix-release/cases"/(t+".json")
        assert digest(file)==sha
        for i,r in read(file)["native_records"].items(): observe(t,r,"release",[t,i])
    for tag in read(HERE/names[7])["summaries"]:
        folder=HERE/"service-specialists"/tag/"train"
        for p in sorted(folder.glob("*.json")):
            for r in read(p): observe(by_name[r["name"]],r,"greedy-"+tag,p.relative_to(HERE).as_posix())
    for p in sorted((HERE/"service-source-transfer/candidates").glob("*/*/*.json")):
        if p.parent.name not in ("fit","selection"): continue
        for r in read(p): observe(by_name[r["name"]],r,"mixture",p.relative_to(HERE).as_posix())
    stats=defaultdict(Counter)
    for t,v in best.items():
        record=v["record"]
        env=course.CourseRide(tasks[t])
        for i,a in enumerate(record["commands"],1): assert env.step(int(a))[1]==(i==record["steps"])
        actual=env.record()
        assert all(record[k]==val for k,val in actual.items()) and actual["success"]
        v["record"]=actual
        old=base["best"].get(t)
        shorter=old["record"]["steps"]-record["steps"] if old else 0
        for key in ("all",tasks[t]["family"]):
            stats[key].update(covered=1,added=old is None,shorter=shorter>0,saved=shorter,replayed=record["steps"],
                              shorter_ten_pct=bool(old and shorter>=2 and 10*shorter>=old["record"]["steps"]))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),prefixes=sealed,stats=stats,sources=attempts,
                    missing=sorted(tasks.keys()-best.keys()),best=best))
    print("Renewed actual native train coverage",dict(stats["all"]),"unreached",len(tasks)-len(best),flush=True)


if __name__=="__main__":
    main()
