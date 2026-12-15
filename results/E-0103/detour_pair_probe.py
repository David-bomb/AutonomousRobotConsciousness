"""Измерить жадное прохождение попарно равных маршрутов с геометрическим обходом."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import torch

from archive_achieved_peak import PARENT
from check_detour_difficulty import lexicographic
from detour_varied_goals import OUT
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides


def main():
    torch.set_num_threads(1)
    pairs=read(OUT/"pairs.json")
    assert pairs["eligible"]
    weights=PARENT/"weights.pt"
    spec=dict(driver=digest(Path(__file__)),bank=digest(OUT/"pairs.json"),weight=digest(weights),
              rule="Pretraining diagnostic only; compare paired greedy native finishes and registered eligibility before presenting any of these new variants for gradient updates.")
    course.register(OUT/"probe-registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    reports={}
    checks=0
    for split in ("train","probe"):
        by=read(OUT/(split+".json"))
        tids=sorted(pairs["parents"][split])
        verify=set(random.Random("E103-matched-detour-check/"+split).sample(tids,min(60,len(tids))))
        outcomes={}
        for band,rows in by.items():
            assert [r["task_id"] for r in rows]==[pairs["parents"][split][tid][band] for tid in tids]
            outcomes[band]=[]
            for i in range(0,len(rows),20):
                if (HERE/"verified-target.json").exists(): return
                chunk=rows[i:i+20]
                path=OUT/"baseline"/split/band/f"{i:04d}.json"
                if not path.exists(): course.register(path,rides(net,chunk,0.,SEED))
                rr=read(path)
                assert [r["name"] for r in rr]==[x["name"] for x in chunk]
                for tid,row,record in zip(tids[i:i+len(chunk)],chunk,rr,strict=True):
                    if tid in verify:
                        source=read(OUT/split/(tid+".json"))["pair"]
                        d,cost=lexicographic(row)
                        assert d==row["feasible_length"]==source["length"] and cost==source[band]["uphill"] and (cost>0)==(band=="outward")
                        checks+=1
                outcomes[band].extend(rr)
        stats=defaultdict(Counter)
        for a,b in zip(outcomes["flat"],outcomes["outward"],strict=True):
            for key in ("all",a["family"]):
                c=stats[key]
                c.update(pairs=1,flat=a["success"],outward=b["success"],flat_only=int(a["success"] and not b["success"]),
                         outward_only=int(b["success"] and not a["success"]),flat_commands=a["steps"],outward_commands=b["steps"],
                         flat_bumps=a["bumps"],outward_bumps=b["bumps"])
        reports[split]=stats
    a,b=reports["train"]["all"],reports["probe"]["all"]
    gate=(a["flat"]-a["outward"])/a["pairs"]>=.10 and b["flat"]>=b["outward"]
    course.register(OUT/"baseline-result.json",dict(registration=digest(OUT/"probe-registration.json"),scores=reports,physical_checks=checks,eligible=gate))
    print("Paired detour greedy",dict(a),dict(b),gate,flush=True)


if __name__=="__main__":
    main()
