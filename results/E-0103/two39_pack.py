"""Подтвердить две зависимые замены одной и той же сети на естественных учебных маршрутах."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from early_family39 import LEADER
from early39_expand import OUT as BANK, key, consistent, validate
from early39_forks import OUT as FORKS
from frontier_data import FOLDER
from leader39_own_choices import OUT as GREEDY
from protocol import HERE, course, digest, read
from second_policy_decisions import orientations, save
from train_policy_drift import network
from two39_choices import OUT as TRIALS

OUT=HERE/"two39-pairs"


def checked(path,sha):
    assert digest(path)==sha
    return read(path)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pairs=read(TRIALS/"result.json")
    assert "twice" in pairs["eligible"]
    reg=checked(TRIALS/"registration.json",pairs["registration"])
    assert digest(LEADER/"weights.pt")==reg["actor"]
    old=checked(BANK/"data.json",reg["bank"])
    assert len(old["parents"])==485 and digest(BANK/"native-states.npz")==old["file"]
    base=checked(GREEDY/"result.json",reg["source"])["cases"]
    fork=checked(FORKS/"result.json",reg["forks"])["cases"]
    tasks={v["task_id"]:v for v in checked(FOLDER/"train.json",reg["train"])["native"]}
    spec=dict(code=digest(Path(__file__)),source=digest(TRIALS/"result.json"),train=reg["train"],bank=reg["bank"],
              actor=reg["actor"],orientations=digest(HERE/"second_policy_decisions.py"),
              validator=digest(HERE/"early39_expand.py"),design="One consistent two-decision success per native "
              "training parent, by return then fewer actions, earlier first and second correction. Verify "
              "original failure, first change only failure, two changes success, shared physical prefixes "
              "and greedy ranking before each change. Retain all eight orientations or reject the parent. "
              "Exclude already represented input states. Preserve existing 485 arrays. At least 25 additional "
              "validation-of-collection parents across four families in the 840 training partition.")
    course.register(OUT/"data-registration.json",spec)
    with np.load(BANK/"native-states.npz",allow_pickle=False) as archive:
        arrays={k:archive[k] for k in archive.files}
    signatures=set(map(key,arrays["packed_grid"],arrays["geometry"],arrays["local"]))
    parents=old["parents"].copy()
    existing={p["task"] for p in parents}
    assert not existing.intersection(pairs["files"])
    extra=[]
    rejected={}
    by_panel={}
    net=network(LEADER/"weights.pt")
    counts=Counter()
    for panel in ("pilot","confirmation"):
        by_panel[panel]=Counter()
        for tid in reg["panels"][panel]:
            if (HERE/"verified-target.json").exists(): return
            if tid not in pairs["files"]: continue
            data=checked(TRIALS/"cases"/(tid+".json"),pairs["files"][tid])
            valid=[p for p in data["trials"] if p["arm"]=="twice" and p["record"]["success"] and p["conflict"]==0]
            if not valid: continue
            best=min(valid,key=lambda p:(-p["record"]["actual_return"],p["record"]["steps"],p["start"],p["changed"]))
            t,j=best["start"],best["changed"]
            row=tasks[tid]
            a=checked(GREEDY/"cases"/(tid+".json"),base[tid])["base"]
            b=checked(FORKS/"cases"/(tid+".json"),fork[tid])["trials"][str(t)]["record"]
            c=best["record"]
            assert t<j and "train" in row["name"] and a["name"]==b["name"]==c["name"]==row["name"]
            assert not a["success"] and not b["success"] and c["success"] and consistent(row,c)
            assert a["commands"][:t]==b["commands"][:t] and b["commands"][:j]==c["commands"][:j]
            pack=[]
            keys=set()
            labels=[]
            for which,(step,old_ride) in enumerate(((t,a),(j,b))):
                loser=int(old_ride["commands"][step])
                winner=int(c["commands"][step])
                assert winner!=loser
                tag=dict(step=step,cmd=winner,reward=c["actual_return"])
                versions=orientations(row,tag,c,net)
                rank=np.argsort(-versions[0][4],kind="stable")[:2].tolist()
                assert rank==[loser,winner]
                for ori,part in enumerate(versions):
                    mirror,turns=divmod(ori,4)
                    mapping=validate(row,old_ride,turns,bool(mirror))
                    pack.append((*part,mapping[loser]))
                    keys.add(key(*part[:3]))
                    counts.update(winning_commands=c["steps"],failed_commands=old_ride["steps"])
                labels.append(dict(task=tid,step=step,helpful=True,family=row["family"],winner=winner,
                                   loser=loser,which=which,trial=pairs["files"][tid],panel=panel))
            if len(keys)!=16 or keys.intersection(signatures):
                rejected[tid]="duplicate observation"
                continue
            signatures.update(keys)
            parents.extend(labels)
            extra.extend(pack)
            by_panel[panel][row["family"]]+=1
    assert len(extra)==(len(parents)-485)*8
    for name,values in zip(("packed_grid","geometry","local","winner","prior","weight","loser"),
                           zip(*extra,strict=True),strict=True):
        arr=arrays[name]
        arrays[name]=np.concatenate((arr,np.asarray(values,dtype=arr.dtype)))
        assert np.array_equal(arrays[name][:485*8],arr)
    file=OUT/"native-states.npz"
    save(file,arrays)
    conf=by_panel["confirmation"]
    eligible=sum(conf.values())>=25 and len(conf)>=4
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),file=digest(file),
             parents=parents,previous=485,excluded=rejected,novel=by_panel,checked=counts,eligible=eligible))
    print("New task pairs",by_panel,"duplicates",len(rejected),"eligible",eligible,flush=True)


if __name__=="__main__":
    main()
