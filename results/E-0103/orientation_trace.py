"""Восстановить индексы тренировочных команд независимо от сохранённой сети."""
from collections import defaultdict
from pathlib import Path
import hashlib
import numpy as np
import torch

from orientation_ties import OUT as SRC, ARMS,STEPS,SEED,create
from remaining_native_training import OUT as BASE,ACQUIRED
from frontier_data import FOLDER
from protocol import HERE,course,digest,read

OUT=HERE/"orientation-trace"


def sequence():
    meta=read(BASE/"data.json")
    order=meta["selected"]
    lengths=[k for s in meta["shards"]for k in s["lengths"]]
    assert len(order)==len(lengths)==725
    added=set(read(ACQUIRED/"result.json")["new"])
    tags={r["task_id"]:r["family"]for r in read(FOLDER/"train.json")["native"]}
    by=defaultdict(lambda:[[],[]])
    for j,t in enumerate(order):by[tags[t]][int(t in added)].append(j)
    starts=np.r_[0,np.cumsum(np.repeat(lengths,8))]
    assert starts[-1]==meta["counts"]["states"]
    draws=np.zeros(int(starts[-1]),np.int32)
    seq=np.random.default_rng(SEED)
    trace=hashlib.sha256(b"E103/slots").digest()
    records={}
    for step in range(1,STEPS[-1]+1):
        ids=seq.integers(len(by),size=96)
        values=seq.random((4,96))
        rotation=seq.integers(8,size=96)
        p=np.zeros(96,np.int64)
        for i,k in enumerate(sorted(by)):
            main,extra=by[k]
            selected=ids==i
            use=selected & (values[2]<len(extra)/(len(main)+len(extra)))
            for mask,options,u in ((selected & ~use,main,0),(use,extra,1)):
                if options:p[mask]=np.asarray(options)[np.floor(values[u,mask]*len(options)).astype(int)]
        slot=8*p+rotation
        x=starts[slot]+np.floor(np.asarray(lengths)[p]*values[3]).astype(int)
        np.add.at(draws,x,1)
        trace=hashlib.sha256(trace+x.astype("<i8").tobytes()).digest()
        if step in (*STEPS,5504):
            exposure=np.add.reduceat(draws,starts[:-1]).reshape(-1,8)
            assert int(exposure.sum())==96*step
            if step==5504:assert trace.hex().startswith("aa24a74e61")
            records[str(step)]=dict(trace=trace.hex(),draws=int(draws.sum()),states=int(np.count_nonzero(draws)),
                total_states=len(draws),orientations=int(np.count_nonzero(exposure)),parents=int(np.count_nonzero(exposure.sum(1))),
                minimum=int(exposure.sum(1).min()),maximum=int(exposure.sum(1).max()))
    return dict(records=records,rng=seq.bit_generator.state)


def main():
    torch.set_num_threads(1)
    cfg=read(SRC/"registration.json")
    assert cfg["train"]==digest(FOLDER/"train.json") and cfg["bank"]==digest(BASE/"data.json")
    assert read(BASE/"registration.json")["additional"]==digest(ACQUIRED/"result.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),registration=digest(SRC/"registration.json"),
        interruption_prefix="aa24a74e61",prefix_hex_digits=10,
        design="Reconstruct all index draws independently from native map families and stored trace lengths. "
               "The superseded 5504-step state retained only a 10 hex digit observed prefix. Compare full hashes "
               "at measured cuts, the final sample generator, Adam counters and exported ordinary Navigator."))
    f=OUT/"sequence.json"
    if not f.exists():course.register(f,sequence())
    v=read(f)
    print([(k,w["draws"],w["parents"],w["orientations"],w["states"])for k,w in v["records"].items()])
    for a in ARMS:
        d=SRC/a
        for b in STEPS:
            path=d/str(b)/"summary.json"
            if not path.exists():continue
            s=read(path)
            assert s["trace"]==v["records"][str(b)]["trace"] and s["weights"]==digest(path.parent/"weights.pt")
            assert s["config"]["registration"]==digest(SRC/"registration.json")
        if not (d/str(STEPS[-1])/"summary.json").exists():continue
        state=torch.load(d/"state.pt",map_location="cpu",weights_only=False)
        assert state["step"]==STEPS[-1] and state["rng"]==v["rng"] and state["trace"].hex()==s["trace"]
        assert all(int(x["step"])==state["step"] for x in state["adam"]["state"].values())
        _,shared=create(a)
        shared.load_state_dict(state["shared"])
        assert len(state["adam"]["state"])==len(list(shared.parameters()))
        w=torch.load(d/str(STEPS[-1])/"weights.pt",map_location="cpu",weights_only=True)["state"]
        err={k:(x-w[k]).abs().max().item() for k,x in shared.weights().items()}
        assert max(err.values())<2e-6
        course.register(OUT/(a+".json"),dict(sequence=digest(f),arm=a,steps=STEPS,weights=s["weights"],
                         state=digest(d/"state.pt"),equal_rng=True,adam_steps=state["step"],error=err))
        print(a,max(err.values()),flush=True)


if __name__=="__main__":main()
