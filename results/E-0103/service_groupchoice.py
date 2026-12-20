"""Причина разрыва между поиском успешной поездки и жадным действием. Только train."""
from collections import Counter
import json
from pathlib import Path
import sys
import torch

from protocol import HERE, course, digest, read
from policy_impl import batch, encode
from service_radial47 import policy
from service_requiredgaps194 import metrics
from service_requiredtransfer194 import verify_tape
from service_groupretention import A, B, WEIGHTS, PARENTS, FOLDER, folder


def probes(initial, rows, cases):
    result, cache = {}, {}
    pending = []
    for key, prefix in cases.items():
        task, step, action = key
        env = course.CourseRide(rows[task])
        assert len(prefix) == step
        for c in prefix:
            assert not env.step(int(c))[1]
        row = dict(key=key, view=env.view(), env=env)
        result[key] = row
        if not env.step(action)[1]:
            pending.append(row)
    while pending:
        views = [p["env"].view() for p in pending]
        new = list(dict.fromkeys(v for v in views if v not in cache))
        for i in range(0,len(new),64):
            items = new[i:i+64]
            q = initial(*batch([encode(v) for v in items],"cpu"))
            cache.update(zip(items,q.argmax(1).tolist(),strict=True))
        pending = [p for p,v in zip(pending,views,strict=True) if not p["env"].step(cache[v])[1]]
    for key, val in result.items():
        rec = val.pop("env").record()
        assert rec["commands"].startswith(cases[key]+str(key[2]))
        verify_tape(rows[key[0]],rec)
        val["record"] = rec
    return result


@torch.inference_mode()
def main(n):
    torch.set_num_threads(1)
    run,actors = {197:(A,WEIGHTS),201:(B,PARENTS)}[n]
    root = HERE/f"group-retention{n}"
    out = root/"first-choice"
    result = read(root/"result.json")
    reg = read(run/"registration.json")
    assert result["complete"] == digest(run/"complete.json") and reg["train"] == digest(FOLDER/"train.json")
    assert reg["temperature"] == .25 and result["registration"] == digest(root/"registration.json")
    course.register(out/"registration.json",dict(code=digest(Path(__file__)), earlier=digest(root/"result.json"),
        reference=result["complete"],train=reg["train"],actors=reg["weights"],device="cpu",
        files={f:digest(HERE/(f+".py")) for f in ("service_groupretention","service_requiredtransfer194","service_requiredgaps194")},
        design="On each successful exploration ride among former failures, find the first action differing "
               "from the frozen initial greedy ride. Measure the gap at that same public input after 32 groups. "
               "Test a single substitution followed by the frozen original actor in the train simulator, "
               "deduplicated by actor, task, step and action. Check the prefix and success separately."))
    rows = {x["task_id"]:x for x in read(FOLDER/"train.json")["native"]}
    assert len(rows)==960 and all("train" in x["name"] for x in rows.values())
    complete = read(run/"complete.json")
    lookup = {(p["parent"],p["seed"],p["group"]):p for p in complete["outcomes"]+complete["repeat"] if p["planned_groups"]==32}
    found, tables = [], {}
    for actor, source in actors.items():
        initial = policy(source/"weights.pt","cpu")
        base = read(root/f"{actor}.json")
        assert base["weights"] == reg["weights"][actor] == digest(source/"weights.pt")
        unique, tasks = {}, []
        for point in (p for p in result["samples"] if p["actor"]==actor):
            seed, width=point["seed"],point["group"]
            path = folder(run,lookup[(actor,seed,width)])
            tape = path.parent/"groups.jsonl"
            after = root/(path.parent.name+".json")
            assert digest(tape)==point["groups"] and digest(after)==point["tape"]
            events=[]
            for raw in tape.read_bytes().splitlines():
                g=json.loads(raw)
                if g["kind"]!="old":
                    continue
                task = g["task"]
                t = base["records"][task]
                assert not t["success"]
                for j,q in enumerate(g["rides"]):
                    if not q["success"]:
                        continue
                    assert q["name"]==t["name"]
                    step=next(i for i,(l,r) in enumerate(zip(t["commands"],q["commands"])) if l!=r)
                    action=int(q["commands"][step])
                    key=(task,step,action)
                    unique[key]=q["commands"][:step]
                    events.append((key,g["group"],j))
            assert len(events)==point["sampled"]["old"]["wins"]
            tasks.append((seed,width,path,read(after)["records"],events))
        probe = probes(initial, rows, unique)
        dest = out/f"{actor}.json"
        course.register(dest,dict(weights=base["weights"],
            changes=[dict(task=k[0],step=k[1],action=k[2],record=v["record"])for k,v in probe.items()]))
        tables[actor]=dict(source=digest(dest),unique=len(unique),single=sum(v["record"]["success"] for v in probe.values()))
        for seed,width,path,after,events in tasks:
            final = policy(path/"weights.pt","cpu")
            for j in range(0,len(events),64):
                part=events[j:j+64]
                tensors=batch([encode(probe[k]["view"]) for k,_,_ in part],"cpu")
                actions=torch.tensor([k[2] for k,_,_ in part])
                before,g0,_=metrics(initial(*tensors),actions)
                updated,g1,_=metrics(final(*tensors),actions)
                for i,(key,group,rollout) in enumerate(part):
                    task,step,action=key
                    t=base["records"][task]
                    assert int(before[i])==int(t["commands"][step])
                    final_t=after[task]
                    kept=final_t["commands"].startswith(unique[key])
                    chosen=bool(updated[i]==action)
                    if kept:
                        assert len(final_t["commands"])>step and int(final_t["commands"][step])==int(updated[i])
                    found.append(dict(actor=actor,task=task,seed=seed,width=width,group=group,rollout=rollout,
                        step=step,initial=int(before[i]),desired=action,final=int(updated[i]),prefix=kept,
                        chosen=chosen,gap0=float(g0[i]),gap1=float(g1[i]),single=probe[key]["record"]["success"],
                        final_win=final_t["success"]))
        print(actor,tables[actor]["unique"],tables[actor]["single"],flush=True)
    assert len(found)==sum(p["sampled"]["old"]["wins"]for p in result["samples"])
    course.register(out/"result.json",dict(registration=digest(out/"registration.json"),tables=tables,events=found))
    print("verified",len(found), "successful exploration rides")


if __name__=="__main__":
    assert len(sys.argv)==2
    main(int(sys.argv[1]))
