"""Измерить перенос двух замороженных онлайн-политик на достигнутые цели двух дальностей."""
from collections import Counter
from pathlib import Path
import torch

from archive_achieved_peak import PARENT
from leader_frontier import ACTOR
from long_achieved_data import OUT
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides


def main():
    torch.set_num_threads(1)
    pairs=read(OUT/"pairs.json")
    spec=dict(code=digest(Path(__file__)),bank=digest(OUT/"pairs.json"),
              train=pairs["training_bank"],probe=pairs["probe_bank"],weights={k:digest(f/"weights.pt") for k,f in (("online28",ACTOR),("online34",PARENT))},
              design="Both policies, frozen, greedy one full physical episode for each of the 442 near and far training tasks and the 16 near and far held tasks. Compare map-paired completions within each distance and between donors. A lower far rate by >=10 percentage points on training or >=3 fewer held successes for online34 prompts a matched preparation on verified successful near or far prefixes in addition to the registered fully online comparison.")
    course.register(OUT/"baseline-registration.json",spec)
    stats={}
    record_sets={}
    for name,parent in (("online28",ACTOR),("online34",PARENT)):
        net=Navigator().eval()
        net.load_state_dict(torch.load(parent/"weights.pt",map_location="cpu",weights_only=True)["state"])
        for split in ("train","probe"):
            stats[name,split]={}
            for band,rows in read(OUT/(split+".json")).items():
                all_r=[]
                for i in range(0,len(rows),20):
                    if (HERE/"verified-target.json").exists(): return
                    chunk=rows[i:i+20]
                    path=OUT/"baseline"/name/split/band/f"{i:04d}.json"
                    if not path.exists(): course.register(path,rides(net,chunk,0.,SEED))
                    r=read(path)
                    assert len(r)==len(chunk) and all(t["name"]==m["name"] for t,m in zip(r,chunk,strict=True))
                    all_r+=r
                wins={tid for tid,r in zip(sorted(pairs[split]),all_r,strict=True) if r["success"]}
                record_sets[name,split,band]=wins
                stats[name,split][band]=dict(wins=len(wins),n=len(rows),commands=sum(r["steps"] for r in all_r),
                    bumps=sum(r["bumps"] for r in all_r),services=sum(r["refuels"]+r["repairs"] for r in all_r))
            n,f=(record_sets[name,split,b] for b in ("near","far"))
            stats[name,split]["near_only"]=len(n-f)
            stats[name,split]["far_only"]=len(f-n)
    gain={}
    for split in ("train","probe"):
        for band in ("near","far"):
            a,b=(record_sets[name,split,band] for name in ("online28","online34"))
            gain[split+"-"+band]=dict(shared=len(a&b),gained=len(b-a),lost=len(a-b))
    counts={n+"-"+s:v for (n,s),v in stats.items()}
    a,b=counts["online34-train"],counts["online34-probe"]
    eligible=(a["near"]["wins"]-a["far"]["wins"])/a["near"]["n"]>=.10 or b["near"]["wins"]-b["far"]["wins"]>=3
    course.register(OUT/"baseline-results.json",dict(registration=digest(OUT/"baseline-registration.json"),scores=counts,change=gain,prepare=eligible))
    print("Achieved distance native baselines",{k:{b:v[b]["wins"] for b in ("near","far")} for k,v in counts.items()},eligible,flush=True)


if __name__=="__main__":
    main()
