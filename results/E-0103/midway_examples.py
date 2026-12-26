"""Парные фрагменты успешных исходных поездок и новых сессий на той же клетке."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from protocol import HERE,course,digest,read
from midway_reset import OUT as BANK,SOURCE,BANDS,moved
from midway_prefixes import OUT as PROOF
from frontier_data import FOLDER,shape
from rotation_probe import transformed,action_map
from maze.grid import wave
from policy_impl import SIDE,encode
from second_policy_decisions import save

OUT=HERE/"midway-examples"


def play(row,ref,ori,positions):
    mirror,turns=divmod(ori,4)
    task=transformed(row,turns,bool(mirror))
    assert shape(task["grid"])==row["geometry"]
    actor=course.CourseRide(task)
    action=action_map(turns,bool(mirror))
    collected={}
    for i,c in enumerate(ref["commands"]):
        a=action[int(c)]
        if i in positions:
            g,geo,vec=encode(actor.view())
            canvas=np.zeros((SIDE,SIDE),np.uint8)
            canvas[:g.shape[0],:g.shape[1]]=g
            collected[i]=(canvas[:,::2]|(canvas[:,1::2]<<4),geo,vec,a)
        assert actor.step(a)[1]==(i+1==ref["steps"])
    rec=actor.record()
    assert ref["success"] and ref["actual_return"]>=.85-1e-8
    for k in ("success","status","steps","actual_return","shortest","services","bumps"):
        assert ref[k]==rec[k]
    return collected


def block(part,rows,originals):
    values=[]
    pairs=[]
    stats=Counter()
    for tid,record in sorted(part.items()):
        row=rows[tid]
        grid=row["grid"]
        dist={p:d for p,d,_ in wave(tuple(grid),[course.locate(grid,"B")])}
        base=originals[tid]["verified"]
        jobs={}
        for band in BANDS:
            z=record[band]
            if z["reason"]!="pair":continue
            t=z["t"]
            v=moved(row,tuple(z["position"]),dist)
            rr=z["replay"]
            assert rr["commands"]==base["commands"][t:] and rr["name"]==v["name"] and rr["steps"]>=8
            assert v["task_id"]==z["task"]
            jobs[band]=(v,t,rr)
        if not jobs:continue
        obs=[play(row,base,ori,{t for _,t,_ in jobs.values()}) for ori in range(8)]
        stats.update(original_trips=8,original_commands=8*base["steps"])
        for band,(v,t,rr)in jobs.items():
            w=min(base["actual_return"],rr["actual_return"])
            pairs.append(dict(task=tid,reset=v["task_id"],family=row["family"],band=band,t=t,weight=w))
            stats.update(reset_trips=8,reset_commands=8*rr["steps"])
            for ori in range(8):
                past=obs[ori][t]
                fresh=play(v,rr,ori,set(range(4)))
                assert past[-1]==fresh[0][-1] and past[1]==fresh[0][1]
                assert np.array_equal(past[2][:8],fresh[0][2][:8])
                assert past[2][79]==0 and fresh[0][2][79]==1
                for state in [past,*(fresh[i]for i in range(4))]:
                    values.append((*state,w))
    assert len(pairs)*40==len(values)>0
    data={name:np.asarray(block,dtype=dtype) for (name,dtype),block in zip(
          (("packed_grid",np.uint8),("geometry",np.int16),("local",np.float32),("action",np.int32),("reward",np.float32)),
          zip(*values),strict=True)}
    return data,pairs,stats


def main():
    torch.set_num_threads(1)
    source=read(BANK/"result.json")
    spec=read(BANK/"registration.json")
    assert source["eligible"] and spec["code"]==digest(HERE/"midway_reset.py")
    assert spec["source"]==digest(SOURCE) and spec["train"]==digest(FOLDER/"train.json")
    assert read(PROOF/"registration.json")["source"]==digest(BANK/"result.json")
    evidence=read(PROOF/"result.json")
    assert evidence["profiles"]["long"]["reset1"]["wins"]==406
    originals=read(SOURCE)["maps"]
    rows={t["task_id"]:t for t in read(FOLDER/"train.json")["native"]}
    forbidden={shape(r["grid"]) for r in read(FOLDER/"probe.json")["native"]+course.bank("stage")+course.assess_rows("dev")}
    assert not {t["geometry"] for t in rows.values()} & forbidden
    assert len(originals)==725 and originals.keys()<=rows.keys()
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),train=spec["train"],source=spec["source"],
        pairs=digest(BANK/"result.json"),proof=digest(PROOF/"result.json"),rotate=digest(HERE/"rotation_probe.py"),
        design="All eligible 700 short and 530 long pairs. For each of 8 physically replayed orientations record "
               "the original cut action and the first four commands with reset A. Keep the smaller of the two "
               "observed returns as a common weight. Only actual successful commands and the corresponding public states."))
    total=Counter()
    tags=[]
    shards=[]
    for name,expected in source["files"].items():
        if (HERE/"verified-target.json").exists():return
        file=BANK/"groups"/name
        assert digest(file)==expected
        receipt=OUT/"shards"/name
        pack=receipt.with_suffix(".npz")
        if not receipt.exists():
            data,pairs,counts=block(read(file),rows,originals)
            save(pack,data)
            course.register(receipt,dict(source=expected,sha=digest(pack),pairs=pairs,counts=counts))
        info=read(receipt)
        assert info["sha"]==digest(pack) and info["source"]==expected
        tags.extend(info["pairs"])
        total.update(info["counts"])
        shards.append(dict(file=pack.name,receipt=digest(receipt),sha=digest(pack)))
    assert Counter(t["band"]for t in tags)=={"short":700,"long":530}
    assert len({(t["task"],t["band"])for t in tags})==1230
    assert len({t["reset"] for t in tags})<=len(tags)
    total.update(pairs=len(tags),parents=len({t["task"]for t in tags}),
                 distinct_resets=len({t["reset"]for t in tags}),states=40*len(tags))
    course.register(OUT/"data.json",dict(registration=digest(OUT/"registration.json"),pairs=tags,counts=total,shards=shards))
    print(total,flush=True)


if __name__=="__main__":main()
