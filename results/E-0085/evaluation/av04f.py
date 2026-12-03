"""Штатное повторное исполнение зарегистрированных учебных лент без выбора ходов."""
from collections import Counter
import sys
import time
import numpy as np
from audit85 import BR,HERE,BANK,rows,get,sha,write,Environment,Status,Level,MOVES

def main():
    stage,mode=sys.argv[1:]
    if stage not in ("AP05p","AP05t") or mode not in ("joint","independent"):
        raise ValueError((stage,mode))
    directory=BR/f"runs/{stage}-{mode}"
    bank=rows(BANK);sp=get(BR/"runs/AP-LOCK/split.json")
    order=np.random.default_rng(85004).permutation(np.array(sum(sp["rl"],[])))[:48*16]
    data=rows(directory/"episodes.jsonl");updates=rows(directory/"updates.jsonl")
    assert len(data)==16*len(updates) and len({r["update"] for r in data})==len(updates)
    counters=Counter();before=time.perf_counter()
    for j,r in enumerate(data):
        u=r["update"]
        assert r["i"]==order[(u-1)*16+(j%16)]
        case=bank[r["i"]]
        text="\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]])
        env=Environment(Level.parse(text))
        for key in ("episode","control"):
            e=r[key]
            assert e["name"]==case["name"] and e["family"]==case["family"]
            assert len(e["moves"])==e["steps"]
            env.reset()
            for a in e["moves"]:
                env.step(MOVES[int(a)])
            assert env.status is not Status.RUNNING and e["status"]==env.status.name
            assert (env.status is Status.SUCCESS)==e["success"]
            assert env.steps==e["steps"] and env.refuels==e["refuels"] and env.repairs==e["repairs"]
            assert abs(e["reward"]-(e["success"]-.0005*min(env.steps,200)))<1e-12
            counters[key+"_success"]+=e["success"];counters[key+"_steps"]+=e["steps"]
        assert abs(r["advantage"]-(r["episode"]["reward"]-r["control"]["reward"]))<1e-12
        counters["nonzero_advantage"]+=r["advantage"]!=0
    import torch
    torch.set_num_threads(1)
    warm=torch.load(BR/f"runs/AP04/{mode}.pt",map_location="cpu",weights_only=True)
    physical={k.removeprefix("physical."):v for k,v in warm.items() if k.startswith("physical.")}
    resume=torch.load(directory/"resume.pt",map_location="cpu",weights_only=True)
    distances={}
    for k,v in physical.items():
        distances[k]=float((resume["physical"][k]-v).abs().max())
    checkpoints={}
    if stage=="AP05t":
        for u in (12,24,48):
            p=directory/f"rl-{u:02d}.pt"
            state=torch.load(p,map_location="cpu",weights_only=True)
            fixed=[k for k in state if not k.startswith("physical.")]
            assert all(torch.equal(state[k],warm[k]) for k in fixed)
            checkpoints[u]=dict(fixed_tensors=len(fixed),sha256=sha(p),
               physical_delta=float(max((state["physical."+k]-v).abs().max() for k,v in physical.items())))
    assert max(distances.values())>0 and any(u["grad"]>0 and u["physical"]>0 for u in updates)
    summary=dict(mode=mode,stage=stage,pairs=len(data),totals=dict(counters),updates=len(updates),
                 gradient_nonzero=sum(u["grad"]>0 for u in updates),checkpoint_deltas=distances,
                 checkpoints=checkpoints,max_reserved=max(u["peak"] for u in updates),
                 episodes_sha256=sha(directory/"episodes.jsonl"),seconds=time.perf_counter()-before)
    write(HERE/f"AV04f-{stage}-{mode}.json",summary)
    print(mode,stage,len(data),summary["gradient_nonzero"],counters)
if __name__=="__main__":
    main()

