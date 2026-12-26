"""Сопоставление двух подтверждённых лидеров на 720 разрешённых учебных стартах."""
from collections import Counter
from pathlib import Path
import torch

from frontier_data import FOLDER
from policy_impl import Navigator
from protocol import HERE, course, digest, read
from retry_candidates import OUT as BANK, rides

OUT=HERE/"leader-overlap"
PARENTS=("grpo-g4-grpo-s95002-family-fixed-r2","grpo-g4-grpo-s95002-retry-group-gradient")


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for pool in read(FOLDER/"train.json").values() for r in pool}
    selected=[(band,tid) for band,tid in read(BANK/"registration.json")["tasks"]]
    assert len(selected)==len({t for b,t in selected})==720
    rows=[tasks[tid] for b,tid in selected]
    assert all("train" in r["name"] for r in rows)
    folders=[HERE/"runs"/name/"131072" for name in PARENTS]
    sources=[]
    for parent in folders:
        receipt=read(parent/"dev-native-cpu-replay.json")
        assert receipt["dev"]==24 and receipt["all_records_equal"] and digest(parent/"weights.pt")==receipt["weights"]
        sources.append(receipt["weights"])
    course.register(OUT/"registration.json",dict(weights=sources,training=digest(FOLDER/"train.json"),
                    tasks=digest(BANK/"registration.json"),script=digest(Path(__file__)),device="frozen CPU greedy"))
    tapes=[]
    for parent in folders:
        file=OUT/(parent.parent.name+".json")
        if not file.exists():
            net=Navigator()
            net.load_state_dict(torch.load(parent/"weights.pt",map_location="cpu",weights_only=True)["state"])
            net.eval()
            results=[rec for i in range(0,len(rows),20) for rec in rides(net,rows[i:i+20],0.,103117)]
            course.register(file,results)
        records=read(file)
        assert [r["name"] for r in records]==[r["name"] for r in rows]
        existing=parent/"train-720/rides.json"
        if existing.exists():
            assert {r["name"]:r for r in records}=={r["name"]:r for r in read(existing)}
        tapes.append(records)
    counts=Counter()
    bands={}
    for (band,tid),a,b in zip(selected,*tapes):
        tag=(a["status"]=="SUCCESS",b["status"]=="SUCCESS")
        key={(False,False):"neither",(True,False):"distance_only",(False,True):"gradient_only",(True,True):"both"}[tag]
        counts[key]+=1
        bands.setdefault(band,Counter())[key]+=1
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),counts=counts,bands=bands))
    print(dict(counts),bands,flush=True)


if __name__=="__main__":
    main()
