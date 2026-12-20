"""Сопоставить новый и исходный уровни без обновления модели."""
from pathlib import Path
from collections import Counter
import torch

from protocol import HERE,course,read,digest,SEED
from service_shortdetours_v2 import OUT as SHORT, BASE, control, TYPES
from service_cycle_transfer179 import cycle
from service_radial47 import policy
from retry_candidates import rides
from service_doublegain49 import ACTOR,OUT as TRANSFER

OUT=HERE/"short-reference-v1"
ACTORS={"winner":ACTOR,"early":TRANSFER/"all4"/"0"}
MODES=("long","short")


def decks(split):
    assert split in ("train","validation")
    rec=read(SHORT/"checks.json")
    assert rec["design"]==digest(SHORT/"design.json") and rec["optimal_lengths_verified"]==600
    cfg=read(SHORT/"design.json")
    assert cfg["code"]==digest(HERE/"service_shortdetours_v2.py")
    assert all(digest(HERE/k)==h for k,h in cfg["code_files"].items())
    assert rec["splits"][split]==digest(SHORT/(split+"-checks.json"))
    checks=read(SHORT/(split+"-checks.json"))
    assert checks["design"]==rec["design"] and checks["control"]==digest(BASE/(split+".json"))
    assert checks["files"][split+".json"]==digest(SHORT/(split+".json"))
    result={"long":control(split),"short":read(SHORT/(split+".json"))}
    names=set()
    ids=set()
    shapes=set()
    for kind in TYPES:
        for x,y in zip(result["long"][kind],result["short"][kind],strict=True):
            for key in ("family","group","required","heading","side","first_site","topology","band","index"):
                assert x[key]==y[key]
            for m in (x,y):
                assert split in m["name"] and not set(m)&{"commands","witness","actions","labels"}
                names.add(m["name"])
                ids.add(m["task_id"])
                shapes.add(m["geometry"])
    assert len(names)==len(ids)==len(shapes)==(1000 if split=="train" else 200)
    return result


def pack(bank):
    return [v for k in TYPES for v in bank[k]]


def run(net,rows):
    result=rides(net,rows,0.,SEED)
    for row,t in zip(rows,result,strict=True):
        assert t["name"]==row["name"] and t["shortest"]==row["feasible_length"]
        if t["success"]:
            assert set(row["required"])<=set(t["services"])
        cycle(row,t)
    return result


def counts(rows,tapes):
    if len(rows) not in (100,500) or len({r["name"] for r in rows})!=len(rows):
        raise ValueError("Wrong service panel size or repeated task")
    groups=Counter()
    for row,t in zip(rows,tapes,strict=True):
        if (row["name"]!=t["name"] or t["geometry"]!=row["geometry"]
                or t["shortest"]!=row["feasible_length"]
                or (t["success"] and (t["steps"]<row["feasible_length"]
                                      or not set(row["required"])<=set(t["services"])))):
            raise ValueError(f"Wrong service ride: {row['name']}")
        course.check_ride(t,row,training=True)
        groups["won"]+=t["success"]
        groups["mandatory"]+=int(bool(row["required"]))*t["success"]
        groups["both"]+=int(len(row["required"])==2)*t["success"]
        groups[row["family"]]+=t["success"]
        groups["steps"]+=t["steps"]
        groups["maps"]+=1
    return dict(groups)


def evaluate(weights,root,bank,reg):
    key=digest(weights)
    net=None
    scores={}
    for mode in MODES:
        folder=root/mode
        rows=pack(bank[mode])
        files={}
        records=[]
        for i in range(0,len(rows),20):
            f=folder/f"{i:04d}.json"
            if not f.exists():
                if (HERE/"verified-target.json").exists():return None
                if net is None:
                    net=policy(weights,"cpu")
                result=run(net,rows[i:i+20])
                course.register(f,dict(registration=reg,weights=key,rides=result))
            block=read(f)
            if (block["registration"]!=reg or block["weights"]!=key
                    or [r["name"] for r in block["rides"]]!=[r["name"] for r in rows[i:i+20]]):
                raise ValueError(f"Wrong service evaluation block: {f}")
            files[f.name]=digest(f)
            records+=block["rides"]
        scores[mode]=counts(rows,records)
        course.register(folder/"result.json",dict(files=files,registration=reg,weights=key,counts=scores[mode]))
    return scores


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    banks={k:decks(k) for k in ("validation","train")}
    for k in ("task_id","geometry","name"):
        assert len({row[k]for bank in banks.values()for group in bank.values()for row in pack(group)})==1200
    assert digest(ACTORS["winner"]/"weights.pt")==read(TRANSFER/"registration.json")["weights"]
    ref,=(p for p in read(TRANSFER/"nominations.json")["points"] if p["arm"]=="all4")
    assert ref["weights"]==digest(ACTORS["early"]/"weights.pt") and ref["dev"]==40 and ref["service"]==61
    course.register(OUT/"registration.json",dict(driver=digest(Path(__file__)),checks=digest(SHORT/"checks.json"),
        code={f:digest(HERE/f)for f in ("service_cycle_transfer179.py","service_radial47.py","retry_candidates.py")},
        actors={k:digest(f/"weights.pt")for k,f in ACTORS.items()},setup=digest(TRANSFER/"nominations.json"),
        design="Frozen initial policies. Compare 100 vs 100 validation and 500 vs 500 train, no updates. Replay each full tape."))
    reg=digest(OUT/"registration.json")
    results={}
    for key,actor in ACTORS.items():
        results[key]={}
        for split,bank in banks.items():
            root=OUT/key/split
            scores=evaluate(actor/"weights.pt",root,bank,reg)
            if scores is None:return
            if split=="validation":
                older=read((TRANSFER/"direct"/"0" if key=="winner" else actor)/"service-assessment.json")
                prior={p["name"]:p for p in older["rides"]}
                for j in range(0,100,20):
                    for t in read(root/"long"/f"{j:04d}.json")["rides"]:
                        assert t==prior[t["name"]]
            print(key,split,scores,flush=True)
            results[key][split]={m:dict(counts=scores[m],file=digest(root/m/"result.json")) for m in MODES}
    course.register(OUT/"result.json",dict(registration=reg,results=results))


if __name__=="__main__":
    main()
