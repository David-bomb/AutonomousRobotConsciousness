"""Один равновесный снимок из двух GRPO общего происхождения, с проверкой на учебных картах."""
from collections import Counter
from pathlib import Path
import torch

from leader_overlap import OUT as SOURCES, PARENTS
from frontier_data import FOLDER
from protocol import HERE, course, digest, read
from policy_impl import Navigator
from retry_candidates import OUT as BANK, rides

OUT=HERE/"mean-initialization"


def main():
    if (HERE/"verified-target.json").exists():
        return
    torch.set_num_threads(1)
    checks=read(SOURCES/"registration.json")
    assert checks["weights"]==[digest(HERE/"runs"/p/"131072/weights.pt") for p in PARENTS]
    registration=dict(weights=checks["weights"],alpha=[.5,.5],seed=95002,training=checks["training"],
           source=digest(SOURCES/"registration.json"),script=digest(Path(__file__)),
           change="single parameter-wise midpoint of two frozen actors sharing the same E-0102 donor",
           arithmetic="float64 on CUDA then cast to source dtype; CPU exact tensor check",
           forecast="one ordinary greedy Navigator on the same 720 train tasks",
           gate="at least as many train successes as stronger parent, including one previously exclusive success of each",
           next="if train gate passes, evaluate frozen initial state on dev/stage and nominate for online GRPO")
    course.register(OUT/"registration.json",registration)
    net=Navigator()
    path=OUT/"weights.pt"
    with torch.inference_mode():
        states=[torch.load(HERE/"runs"/p/"131072/weights.pt",map_location="cpu",weights_only=True)["state"] for p in PARENTS]
        assert list(net.state_dict())==list(states[0])==list(states[1])
        midpoint={}
        for name,a in states[0].items():
            b=states[1][name]
            assert a.shape==b.shape and a.dtype==b.dtype and a.is_floating_point()
            combined=((a.to(device="cuda",dtype=torch.float64)+b.to(device="cuda",dtype=torch.float64))*.5).to(dtype=a.dtype,device="cpu")
            assert torch.equal(combined,((a.double()+b.double())*.5).to(dtype=a.dtype))
            midpoint[name]=combined
        net.load_state_dict(midpoint)
        if not path.exists():
            course.trainer.freeze(net,path)
        saved=torch.load(path,map_location="cpu",weights_only=True)["state"]
        assert all(torch.equal(saved[k],v) for k,v in midpoint.items())
    # All map interaction in this screen is frozen CPU inference; averaging is complete.
    net.eval()
    rows_by_id={r["task_id"]:r for pool in read(FOLDER/"train.json").values() for r in pool}
    selected=[rows_by_id[tid] for band,tid in read(BANK/"registration.json")["tasks"]]
    assert len(selected)==len({r["name"] for r in selected})==720 and all("train" in r["name"] for r in selected)
    file=OUT/"train-720.json"
    if not file.exists():
        records=[r for i in range(0,len(selected),20) for r in rides(net,selected[i:i+20],0.,103117)]
        course.register(file,records)
    parent_tapes=[read(SOURCES/(p+".json")) for p in PARENTS]
    result=read(file)
    counts=Counter()
    for row,a,b,c in zip(selected,*parent_tapes,result,strict=True):
        assert row["name"]==a["name"]==b["name"]==c["name"]
        x,y,z=(r["status"]=="SUCCESS" for r in (a,b,c))
        counts.update(distance=x,gradient=y,mean=z,first_exclusive_and_mean=x and not y and z,
                      second_exclusive_and_mean=y and not x and z,mean_only=z and not x and not y)
    gate=counts["mean"]>=max(counts["distance"],counts["gradient"]) and min(counts["first_exclusive_and_mean"],counts["second_exclusive_and_mean"])>0
    receipt=dict(weights=digest(path),totals=counts,gate=gate,tape=digest(file),registration=digest(OUT/"registration.json"))
    course.register(OUT/"train-result.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    main()
