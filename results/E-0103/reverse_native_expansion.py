"""Подтвердить прирост банка из 725 карт и сохранить неизменные маршруты парного контроля."""
from collections import Counter
from pathlib import Path
from frontier_data import FOLDER,shape
from orientation37_sources import OUT as GREEDY
from protocol import HERE,course,digest,read
from remaining_native_rollouts import BANK as ORIGINAL,OUT as ADDED
from remaining_native_training import OUT as BASE
from repeated_ride_data import CHUNK,write_shard
from reverse_unreached_exploration import OUT as COLLECT

OUT=HERE/"reverse-native-expansion"


def main():
    spec=dict(code=digest(Path(__file__)),baseline=digest(BASE/"data.json"),base703=digest(ORIGINAL/"result.json"),
              add22=digest(ADDED/"result.json"),paired=digest(COLLECT/"result.json"),greedy=digest(GREEDY/"result.json"),
              design="Certify the complementary acquisitions under paired forward/backward rollouts of the same frozen dev37. "
              "Build a 730-map direct-search bank from exact historical 725 plus all five forward successes. Preserve every "
              "one of these 730 action tapes verbatim when adding the 41 inverse-only newly solved original maps (771). "
              "On both-direction winners retain the shortest available DIRECT tape in both training arms to isolate coverage. "
              "Separately verify the shortest tape, even if an inverse is shorter, from the acquisition report. Re-drive all "
              "771 selected original tapes with initial stocks at original A, audit native greedy source equality, and pack "
              "only the 46 extra physical rides under all eight orientations. Register native training only if >=20 maps "
              "exclusive to the inverse direction represent >=4 families.")
    course.register(OUT/"registration.json",spec)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    old={t:v["record"] for t,v in read(ORIGINAL/"result.json")["best"].items()}
    old.update({t:v["record"] for t,v in read(ADDED/"result.json")["new"].items()})
    assert set(old)==set(read(BASE/"data.json")["selected"]) and len(old)==725
    acquired=read(COLLECT/"result.json")
    prior=read(GREEDY/"result.json")
    direct=[]
    inverse=[]
    native={}
    original_greedy={}
    for name,sha in prior["for37"]["train"].items():
        path=GREEDY/"train"/name
        assert digest(path)==sha
        original_greedy.update({r["name"]:r for r in read(path)})
    def replay(t,r):
        env=course.CourseRide(tasks[t])
        for i,a in enumerate(r["commands"],1): assert env.step(int(a))[1]==(i==r["steps"])
        assert env.record()==r and r["success"]
    for tid,sha in acquired["cases"].items():
        path=COLLECT/"cases"/(tid+".json")
        assert digest(path)==sha and tid not in old
        d=read(path)
        assert d["forward"][0]==original_greedy[tasks[tid]["name"]]
        f=[r for r in d["forward"] if r["success"]]
        b=[r["native"] for r in d["inverse"] if r["native"] is not None and r["native"]["success"]]
        if not f and not b: continue
        key=lambda r:(r["steps"],r["commands"])
        assert min(f+b,key=key)==acquired["actual"][tid]
        replay(tid,acquired["actual"][tid])
        if f: direct.append(tid)
        else: inverse.append(tid)
        native[tid]=min(f or b,key=key)
    assert sorted(native)==sorted(acquired["actual"]) and len(direct)==5 and len(inverse)==41
    costs=Counter()
    for t,r in (old|native).items():
        replay(t,r)
        costs.update(maps=1,commands=r["steps"])
    ex={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    assert all(v["geometry"] not in ex for v in tasks.values())
    ids=sorted(native)
    wins={t:[r] for t,r in native.items()}
    chunks=[]
    for i in range(0,len(ids),CHUNK):
        if (HERE/"verified-target.json").exists(): return
        group=ids[i:i+CHUNK]
        f=OUT/"shards"/f"{i//CHUNK:03d}.npz"
        receipt=f.with_suffix(".json")
        if not receipt.exists(): course.register(receipt,write_shard(f,group,tasks,wins,ex))
        meta=read(receipt)
        assert meta["ids"]==group and digest(f)==meta["sha"] and meta["lengths"]==[native[t]["steps"] for t in group]
        chunks.append(meta)
    fam=Counter(tasks[t]["family"] for t in inverse)
    scope=dict(states=sum(c["states"] for c in chunks),parents=len(ids),rides=8*len(ids))
    course.register(OUT/"data.json",dict(registration=digest(OUT/"registration.json"),base=725,direct=sorted(direct),inverse=sorted(inverse),
                    selected=ids,shards=chunks,counts=scope,coverage=costs,families=fam,eligible=len(inverse)>=20 and len(fam)>=4))
    print("Physical native bank",dict(costs),"forward additions",len(direct),"strictly inverse",len(inverse),dict(fam),flush=True)


if __name__=="__main__": main()
