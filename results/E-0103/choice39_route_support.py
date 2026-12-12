"""Проверить совместимость всех наблюдаемых команд на полных успешных поездках сети 39."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from cohort39_data import pack
from early_family39 import LEADER
from frontier_data import FOLDER
from leader39_choice_pack import OUT as FORKS
from leader39_own_choices import OUT as SOURCE
from protocol import HERE, course, digest, read
from second_policy_decisions import save
from train_policy_drift import network
from hashlib import sha256

OUT=HERE/"choice39-route-support"


def main():
    torch.set_num_threads(1)
    tasks=read(FOLDER/"train.json")["native"]
    cases=read(SOURCE/"result.json")["cases"]
    helpful={p["task"]:p for p in read(FORKS/"data.json")["parents"] if p["helpful"]}
    spec=dict(code=digest(Path(__file__)),packer=digest(HERE/"cohort39_data.py"),source=digest(LEADER/"weights.pt"),
              cases=digest(SOURCE/"result.json"),choices=digest(FORKS/"data.json"),train=digest(FOLDER/"train.json"),
              design="All 301 full native train successes of greedy39 plus all 138 genuine successes produced by "
                     "changing exactly one observed command on one original failed map and restoring greedy39. "
                     "Reassemble every public encoded input of every full native winning tape. Measure whether any "
                     "identical encoded input prescribes two different winning commands, within/across maps, "
                     "including later returns to a repaired state. Prove agreement with the source argmax on each "
                     "ordinary command before and after each intervention. Group by original retained versus newly "
                     "rescued parents. Qualify an own-route retention preparation only if >=100 of the helpful "
                     "winning tapes and >=95% of the original 301 are compatible with one joint deterministic "
                     "public-input action on every visited state. Do not construct or evaluate a lookup policy.")
    course.register(OUT/"registration.json",spec)
    net=network(LEADER/"weights.pt")
    prescriptions=defaultdict(set)
    by_parent={}
    files={}
    details={}
    totals=defaultdict(Counter)
    for row in tasks:
        if (HERE/"verified-target.json").exists(): return
        tid=row["task_id"]
        src=SOURCE/"cases"/(tid+".json")
        assert digest(src)==cases[tid]
        c=read(src)
        if not c["base"]["success"] and tid not in helpful: continue
        p=helpful.get(tid)
        if p:
            assert not c["base"]["success"]
            tape=next(z["record"] for z in c["choices"] if z["event"]=="helpful" and z["step"]==p["step"] and z["alternative"]==p["winner"])
        else:
            tape=c["base"]
        assert tape["success"]
        shard=OUT/"shards"/(tid+".npz")
        receipt=shard.with_suffix(".json")
        if not receipt.exists():
            arrays=pack(net,row,[tape])
            mismatch=np.flatnonzero(arrays["logp"][arrays["state"]].argmax(1)!=arrays["action"]).tolist()
            assert mismatch==([p["step"]] if p else [])
            unique=[sha256(grid.tobytes()+geo.astype("<i2").tobytes()+loc.astype("<f4").tobytes()).hexdigest()
                    for grid,geo,loc in zip(arrays["packed_grid"],arrays["geometry"],arrays["local"],strict=True)]
            save(shard,arrays)
            course.register(receipt,dict(task=tid,source=cases[tid],sha=digest(shard),keys=unique,
                            at=p["step"] if p else None,reward=tape["actual_return"],commands=tape["commands"]))
        d=read(receipt)
        assert d["source"]==cases[tid] and d["sha"]==digest(shard) and d["commands"]==tape["commands"]
        with np.load(shard,allow_pickle=False) as a:
            pairs={(d["keys"][i],int(v)) for i,v in zip(a["state"],a["action"],strict=True)}
        for key,cmd in pairs: prescriptions[key].add(cmd)
        by_parent[tid]=pairs
        files[tid]=digest(receipt)
        kind="rescued" if p else "preserved"
        totals[kind].update(parents=1,commands=len(tape["commands"]),original_disagreements=int(bool(p)))
        details[tid]=dict(family=row["family"],kind=kind)
    ambiguous={k for k,v in prescriptions.items() if len(v)>1}
    for tid,pairs in by_parent.items():
        hits={k for k,v in pairs}&ambiguous
        internal=len({k for k,v in pairs})<len(pairs)
        tidy=not hits
        c=totals[details[tid]["kind"]]
        c.update(compatible=int(tidy),incompatible=int(not tidy),within_map=int(internal))
        details[tid].update(compatible=tidy,within_map=internal,conflicts=sorted(hits))
    assert totals["rescued"]["parents"]==138 and totals["preserved"]["parents"]==301
    gate=totals["rescued"]["compatible"]>=100 and totals["preserved"]["compatible"]>=.95*301
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),totals=totals,
                    distinct_inputs=len(prescriptions),conflicting_inputs=len(ambiguous),eligible=gate,parents=details,files=files))
    print("Joint native route targets",dict(totals),len(ambiguous),gate,flush=True)


if __name__=="__main__": main()
