"""Отделить результат трёх сопоставимых подготовок от последующих 4096 команд широкого донора."""
from collections import Counter, defaultdict
from pathlib import Path
import torch

from frontier_data import FOLDER
from paired_policy_student import OUT as BANK
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from retry_candidates import rides
from service_specialists import OUT as SOURCES

OUT=HERE/"paired-gain-attribution"


def main():
    torch.set_num_threads(1)
    tasks=read(FOLDER/"train.json")["native"]
    models={k:BANK/k/"models/warm/2048" for k in ("prior","chosen","hard")}
    source=read(SOURCES/"registration.json")["actors"]["candidate1"]
    assert read(HERE/source["path"]/"summary.json")["config"]["source_weights"]==digest(models["hard"]/"weights.pt")
    spec=dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),metadata=digest(BANK/"data.json"),
              raw=digest(HERE/"elite-initialization/data-registration.json"),weights={k:digest(f/"weights.pt") for k,f in models.items()},
              online=source["weights"],baseline=digest(SOURCES/"result.json"),
              design="The 33-dev online broad donor finished 341/960 native train maps, versus 279 for its earlier source34. "
              "Compare all three PREPARATORY single policies at the SAME 2048 supervised updates from exactly that ancestor, "
              "then its hard-action student before/after the first actual GRPO budget. Evaluate each frozen net from native train A. "
              "Describe gain/loss on parents with or without a demonstrated disagreement where the older actor's full suffix won, "
              "and with or without direct original-428 positive examples. All parents may contribute prior occupancy anchors or "
              "have appeared in earlier training; availability of a recorded target is not a globally held-out split. "
              "Use pre-existing native40 and dev100 scores. This is a fixed analysis of successful training conditions; "
              "no changes to data, loss, actor, or collection on development maps.")
    course.register(OUT/"registration.json",spec)
    initial={t for t in read(HERE/"elite-initialization/data-registration.json")["parents"]}
    flags={}
    for r in read(BANK/"data.json")["shards"]:
        tid=r["task"]
        path=BANK/"shards"/(tid+".json")
        assert digest(path)==r["receipt"]
        tags=read(path)["tags"]
        flags[tid]=dict(alternative=any(t["kind"]=="decision" and t["winner"]=="old" for t in tags),direct=tid in initial)
    def archived(k):
        return {r["name"]:r for f in (SOURCES/k/"train").glob("*.json") for r in read(f)}
    before=archived("leader34")
    current=archived("candidate1")
    sets={"leader34":before,"online-hard":current}
    for k,folder in models.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"])
        cases={}
        for i in range(0,len(tasks),20):
            if (HERE/"verified-target.json").exists(): return
            group=tasks[i:i+20]
            f=OUT/k/f"{i:04d}.json"
            if not f.exists(): course.register(f,rides(net,group,0.,SEED))
            rs=read(f)
            assert [r["name"] for r in rs]==[r["name"] for r in group]
            cases.update({r["name"]:r for r in rs})
        assert len(cases)==960
        sets[k]=cases
        print("Equal-budget paired student",k,sum(r["success"] for r in cases.values()),flush=True)
    comparisons={}
    for x,y in (("leader34","prior"),("leader34","chosen"),("leader34","hard"),("prior","hard"),("chosen","hard"),
                ("hard","online-hard"),("leader34","online-hard")):
        counts=defaultdict(Counter)
        for row in tasks:
            t,n=row["task_id"],row["name"]
            a,b=sets[x][n]["success"],sets[y][n]["success"]
            obs=flags[t]
            for label in ("all","alternative-"+str(int(obs["alternative"])),"direct-"+str(int(obs["direct"])),
                          f"alternative-{int(obs['alternative'])}-direct-{int(obs['direct'])}","family-"+row["family"]):
                counts[label].update(maps=1,before=a,after=b,new=b and not a,lost=a and not b)
        comparisons[x+"/"+y]=counts
    evaluated={k:dict(dev=read(p/"summary.json")["dev"],held40=read(p/"summary.json")["probe"]["native"]["wins"]) for k,p in models.items()}
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),comparisons=comparisons,snapshots=evaluated))
    print("Pairwise native attribution",{k:dict(v["all"]) for k,v in comparisons.items()},flush=True)


if __name__=="__main__":
    main()
