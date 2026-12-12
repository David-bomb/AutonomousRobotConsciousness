"""На каких дистанциях от настоящего B агенты теряют исходные трудные учебные карты."""
from collections import Counter,defaultdict
from pathlib import Path
import torch
from frontier_data import FOLDER,BANDS
from policy_impl import Navigator
from protocol import HERE,SEED,course,digest,read
from remaining_finish_approach import OUT as APPROACH
from remaining_native_rollouts import BANK,OUT as RETRIES
from retry_candidates import rides
from service_specialists import OUT as TEACHERS

OUT=HERE/"remaining-distance-profile"


def main():
    torch.set_num_threads(1)
    tasks=read(FOLDER/"train.json")
    sources=read(TEACHERS/"registration.json")["actors"]
    keys=("leader34","candidate1")
    spec=dict(driver=digest(Path(__file__)),bank=digest(FOLDER/"train.json"),closed=digest(RETRIES/"result.json"),
              approach=digest(APPROACH/"result.json"),sources={k:sources[k] for k in keys},
              design="Use the already registered five distance bands with original B on all 960 native training geometries. "
              "Compare ordinary single-view greedy wins of the two frozen actors (overall34 and broad33) on published starts, "
              "then their pre-existing original native rides. Report eligible denominators in each band and paired changes "
              "within parent; nearby start placements are distinct, not nested progress along the same route. Profile the "
              "703 historical natives with an observed success, the 22 newly reached by the independent draws, and the 235 "
              "that none of 96 retries could finish. No training, no states carried across episodes, no validation labels.")
    course.register(OUT/"registration.json",spec)
    old=set(read(BANK/"result.json")["best"])
    new=set(read(RETRIES/"result.json")["new"])
    groups={r["geometry"]:("old703" if r["task_id"] in old else "new22" if r["task_id"] in new else "unresolved235") for r in tasks["native"]}
    assert len(groups)==960 and Counter(groups.values())=={"old703":703,"new22":22,"unresolved235":235}
    out={}
    for k in keys:
        weights=HERE/sources[k]["path"]/"weights.pt"
        assert digest(weights)==sources[k]["weights"]
        net=Navigator().eval()
        net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
        answers=defaultdict(dict)
        details=defaultdict(lambda:defaultdict(Counter))
        hashes={}
        for b in BANDS:
            rows=tasks[b]
            assert len({r["geometry"] for r in rows})==len(rows)
            for i in range(0,len(rows),20):
                if (HERE/"verified-target.json").exists(): return
                sub=rows[i:i+20]
                f=(TEACHERS/k/"train" if b=="native" else OUT/k/b)/f"{i:04d}.json"
                if not f.exists():
                    assert b!="native"
                    course.register(f,rides(net,sub,0.,SEED))
                batch=read(f)
                assert [v["name"] for v in batch]==[r["name"] for r in sub]
                hashes[f.relative_to(HERE).as_posix()]=digest(f)
                for r,ride in zip(sub,batch,strict=True):
                    g=r["geometry"]
                    answers[g][b]=bool(ride["success"])
                    for label in (groups[g],groups[g]+"/"+r["family"],"all"):
                        details[label][b].update(maps=1,won=ride["success"],commands=ride["steps"])
        paired=defaultdict(lambda:defaultdict(Counter))
        for g,measurements in answers.items():
            for a,b in zip(BANDS,BANDS[1:]):
                if a not in measurements or b not in measurements: continue
                v,w=measurements[a],measurements[b]
                paired[groups[g]][a+"/"+b].update(maps=1,near_only=v and not w,far_only=w and not v,both=v and w,neither=not v and not w)
        out[k]=dict(totals=details,paired=paired,files=hashes)
        print("Original-goal distance outcomes on 235 unmastered geometries",k,{b:dict(c) for b,c in details["unresolved235"].items()},flush=True)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),actors=out))


if __name__=="__main__": main()
