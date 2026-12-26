"""Проверить реальную трудность пар учебных сервисных финишей до начала оптимизации."""
from collections import Counter
from pathlib import Path
import torch

from archive_achieved_peak import PARENT
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from service_goal_holdout import OUT


def main():
    torch.set_num_threads(1)
    pairs=read(OUT/"pairs.json")
    assert pairs["eligible"]
    spec=dict(code=digest(Path(__file__)),bank=digest(OUT/"pairs.json"),donor=digest(PARENT/"weights.pt"),
              rule="Single unchanged greedy online34 on every frozen native-physics pair. Training has 140 pairs on 78 geometries; held has 17 pairs on 17 other geometries selected without policy outcomes. Report paired discordance at map-pair level; gate as preregistered.")
    course.register(OUT/"baseline-registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    result={}
    for split in ("train","probe"):
        outcome={}
        for kind,rows in read(OUT/(split+".json")).items():
            path=OUT/"baseline"/split/(kind+".json")
            if not path.exists():
                records=[]
                for i in range(0,len(rows),20):
                    if (HERE/"verified-target.json").exists(): return
                    records.extend(rides(net,rows[i:i+20],0.,SEED))
                course.register(path,records)
            outcome[kind]=read(path)
            assert [r["name"] for r in rows]==[r["name"] for r in outcome[kind]]
        c=Counter()
        for h,s in zip(outcome["hard"],outcome["safe"],strict=True):
            assert h["geometry"]==s["geometry"] and abs(h["shortest"]-s["shortest"])<=2
            c.update(pairs=1,hard=h["success"],safe=s["success"],both=h["success"] and s["success"],
                     hard_only=h["success"] and not s["success"],safe_only=s["success"] and not h["success"],
                     hard_commands=h["steps"],safe_commands=s["steps"])
        result[split]=c
    a,b=result["train"],result["probe"]
    gate=(a["safe"]-a["hard"])/a["pairs"]>=.10 and b["hard"]<=b["safe"]
    course.register(OUT/"baseline-result.json",dict(registration=digest(OUT/"baseline-registration.json"),scores=result,eligible=gate))
    print("Physical reached service targets",result,gate,flush=True)


if __name__=="__main__": main()
