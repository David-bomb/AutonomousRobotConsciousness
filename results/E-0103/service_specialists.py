"""Проверить перенос навыка трёх уже обученных GRPO, которые прошли по три обязательных объезда на dev."""
from pathlib import Path
import torch

from achieved34_train import OUT as TRIPS
from archive_achieved_peak import PARENT
from frontier_data import FOLDER
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from replay_leader import replay
from retry_candidates import rides
from series_service_coverage import OUT as SERIES
from service_avoidance_audit import OUT as LABELS
from service_goal_holdout import OUT as SERVICE

OUT = HERE / "service-specialists"


def paired(before,after,hard):
    a={r["name"] for r in before if r["success"]}
    b={r["name"] for r in after if r["success"]}
    names={r["name"] for r in before}
    assert names=={r["name"] for r in after} and len(before)==len(after)==len(names) and set(hard)<=names
    result={}
    for k,s in (("all",names),("mandatory",set(hard)),("other",names-set(hard))):
        x,y=a&s,b&s
        result[k]=dict(n=len(s),donor=len(x),wins=len(y),shared=len(x&y),gained=len(y-x),lost=len(x-y))
    return result


def main():
    torch.set_num_threads(1)
    history=read(SERIES/"result.json")
    ranked=sorted((k for k,r in history["points"].items() if len(r["hard"])==history["peak_single"]),
                  key=lambda k:(-history["points"][k]["dev"],k))
    assert history["peak_single"]==3 and len(ranked)==3
    actors={"leader34":PARENT,**{f"candidate{i+1}":HERE/k for i,k in enumerate(ranked)}}
    registered={k:dict(path=p.relative_to(HERE).as_posix(),weights=digest(p/"weights.pt")) for k,p in actors.items()}
    spec=dict(driver=digest(Path(__file__)),actors=registered,selection=digest(SERIES/"result.json"),train=digest(FOLDER/"train.json"),
              held=digest(FOLDER/"probe.json"),service=digest(SERVICE/"probe.json"),difficulty=digest(LABELS/"result.json"),
              design="Take all three frozen online snapshots with 3/8 mandatory dev detours at the fixed 340-snapshot cutoff, plus "
              "the overall leader34. Independently replay frozen dev action tapes and records. On the full 960 original training "
              "and 40 held-native geometries evaluate each unchanged single greedy Navigator from A. Evaluate all four on 17 "
              "separate held matched safe/hard service pairs. Keep all denominators distinct. Determine whether the retrospective "
              "dev observation corresponds to a broader transfer on physically mandatory original maps. Nominate a different "
              "initialization only if it gains at least three net mandatory native training maps over donor34, with at most ten "
              "lost net finishes across the full train960, and at least matches donor34 on the 17 hard held goals. Between eligible "
              "initializations rank by total native train wins, then hard native train wins, then hard held17 wins, then name. "
              "Consider only true single-policy online training. Dataset labels or the selected policy identity are never inputs.")
    course.register(OUT/"registration.json",spec)
    train=read(FOLDER/"train.json")["native"]
    held=read(FOLDER/"probe.json")["native"]
    service=read(SERVICE/"probe.json")
    splits={"train":train,"held":held,"service-safe":service["safe"],"service-hard":service["hard"]}
    table=read(LABELS/"result.json")["maps"]
    hard={k:{n for n,item in table[k].items() if item["classification"]=="no_safe_geodesic"} for k in ("train","held")}
    assert len(hard["train"])==62 and len(hard["held"])==4
    donor={}
    summaries={}
    for tag,folder in actors.items():
        if (HERE/"verified-target.json").exists(): return
        replayed=replay(folder)
        assert replayed["all_records_equal"] and replayed["weights"]==registered[tag]["weights"]
        net=Navigator().eval()
        net.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True)["state"])
        summary={"dev":replayed["dev"],"verified_dev_commands":replayed["commands"]}
        for split,rows in splits.items():
            path=OUT/tag/split
            results=[]
            for start in range(0,len(rows),20):
                group=rows[start:start+20]
                part=path/f"{start:04d}.json"
                if not part.exists():
                    if tag=="leader34" and split=="train":
                        batch=[read(TRIPS/"cases"/(r["task_id"]+".json"))["greedy"] for r in group]
                    elif tag=="leader34" and split=="held":
                        by={r["name"]:r for r in read(HERE/"achieved34-profile/held34.json")}
                        batch=[by[r["name"]] for r in group]
                    else:
                        batch=rides(net,group,0.,SEED)
                    course.register(part,batch)
                batch=read(part)
                assert [r["name"] for r in batch]==[r["name"] for r in group]
                results.extend(batch)
            if tag=="leader34": donor[split]=results
            summary[split]=paired(donor[split],results,hard.get(split,()))
        summaries[tag]=summary
        print("Service candidate",tag,summary["dev"],summary["train"]["all"],summary["train"]["mandatory"],
              summary["held"]["mandatory"],summary["service-hard"]["all"],flush=True)
    donor=summaries["leader34"]
    eligible=[k for k,r in summaries.items() if r["train"]["mandatory"]["wins"]>=donor["train"]["mandatory"]["wins"]+3
              and r["train"]["all"]["wins"]>=donor["train"]["all"]["wins"]-10
              and r["service-hard"]["all"]["wins"]>=donor["service-hard"]["all"]["wins"]]
    chosen=min(eligible,key=lambda k:(-summaries[k]["train"]["all"]["wins"],-summaries[k]["train"]["mandatory"]["wins"],
               -summaries[k]["service-hard"]["all"]["wins"],k)) if eligible else None
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),summaries=summaries,
                    eligible=eligible,nominee=chosen))
    print("Transfer source",chosen,flush=True)


if __name__=="__main__":
    main()
