"""Выигрыш от каждой из восьми команд при неизменном жадном продолжении."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from first_correction import OUT as FORKS
from frontier_data import FOLDER
from native_success_inventory import OUT as ARCHIVE
from native_suffix_probe import PARENT
from policy_impl import Navigator, SIDE, batch, encode
from protocol import HERE, course, digest, read
from review_revision import revised

OUT=HERE/"rollout-values"


def replay_prefix(env, prefix):
    for i, cmd in enumerate(prefix, 1):
        _, done = env.step(int(cmd))
        if done:
            raise ValueError(f"Unexpected terminal state at prefix command {i}")


@torch.inference_mode()
def visit(net,cache,views):
    fresh=list(dict.fromkeys(v for v in views if v not in cache))
    for start in range(0,len(fresh),32):
        vs=fresh[start:start+32]
        q=net(*batch([encode(v) for v in vs],"cpu"))
        for v,a,logp in zip(vs,q.argmax(1).tolist(),(q/.25).log_softmax(1).tolist(),strict=True):
            cache[v]=(a,logp)


def points(net,row,archive,cache):
    if archive is None:
        return {0:"unsolved-start"}
    env=course.CourseRide(row)
    tape=archive["commands"]
    views=[]
    for i,cmd in enumerate(tape,1):
        views.append(env.view())
        _,done=env.step(int(cmd))
        if done!=(i==len(tape)):
            raise ValueError(f"Incorrect archive termination at command {i}")
    visit(net,cache,views)
    agree=[i for i,v in enumerate(views) if cache[v][0]==int(tape[i])]
    differ=[i for i,v in enumerate(views) if cache[v][0]!=int(tape[i])]
    selected={0:"archive-start"}
    if agree:
        selected[agree[len(agree)//2]]="agreement"
    if differ:
        selected[differ[-1]]="last-difference"
        selected[differ[len(differ)//2]]="middle-difference"
        selected[differ[0]]="first-difference"
    return selected


def eight(net,row,prefix,cache):
    envs=[course.CourseRide(row) for _ in range(8)]
    for env in envs:
        replay_prefix(env,prefix)
    root=envs[0].view()
    assert all(env.view()==root for env in envs)
    visit(net,cache,[root])
    greedy,old=cache[root]
    active=[a for a,env in enumerate(envs) if not env.step(a)[1]]
    while active:
        views=[envs[a].view() for a in active]
        visit(net,cache,views)
        active=[a for a,v in zip(active,views,strict=True) if not envs[a].step(cache[v][0])[1]]
    results=[env.record() for env in envs]
    assert all(r["commands"].startswith(prefix+str(a)) and r["steps"]==len(r["commands"]) for a,r in enumerate(results))
    return encode(root),dict(prefix=prefix,greedy=greedy,old=old,rides=results)


def main():
    torch.set_num_threads(1)
    tasks={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    best=read(ARCHIVE/"success-inventory.json")["best"]
    fixes=read(FORKS/"result.json")["counts"]
    assert fixes["improved"]>fixes["lost"] and len(tasks)==960
    weights=PARENT/"weights.pt"
    ids=sorted(tasks)
    reg=dict(train=digest(FOLDER/"train.json"),archive=digest(ARCHIVE/"success-inventory.json"),
             source=digest(FORKS/"result.json"),weights=digest(weights),ids=ids,script=digest(Path(__file__)),
             design="All 960 released native training maps. On the 428 archived own winning tapes choose A, median agreeing decision, first/median/last differing decision of frozen 25/100 actor, deduplicated by within-trip index. On other 532 maps choose A. At each point replay the actual native prefix, execute all eight actions in separate episodes and use the same greedy frozen actor thereafter to natural termination. Full undiscounted native terminal reward for each action. Training-only rollout estimates conditioned on the actual simulator history. No extra learner inputs.",
             crosscheck="For the earliest difference, the greedy arm and the archive-action arm must give exactly the independently recorded intervention rides. Never infer return from a shared blind view; cache only actor outputs.")
    revised(OUT/"data-registration.json",OUT/"data-registration-v2.json",reg,"script")
    net=Navigator().eval()
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state"])
    arrays={k:[] for k in ("grids","geometry","local","old","returns","parent","index")}
    totals=Counter()
    by_kind={}
    for parent,tid in enumerate(ids):
        row=tasks[tid]
        archive=best.get(tid)
        file=OUT/"maps"/(tid+".json")
        if not file.exists():
            cache={}
            cases=[]
            for idx,kind in sorted(points(net,row,archive,cache).items()):
                prefix=archive["commands"][:idx] if archive else ""
                _,experiment=eight(net,row,prefix,cache)
                if kind=="first-difference":
                    independent=read(FORKS/"pairs"/(tid+".json"))
                    assert idx==independent["decision"]["index"]
                    assert experiment["rides"][experiment["greedy"]]==independent["baseline"]
                    assert experiment["rides"][int(archive["commands"][idx])]==independent["changed"]
                cases.append(dict(index=idx,kind=kind,**experiment))
            course.register(file,dict(task=tid,weights=reg["weights"],cases=cases))
        receipt=read(file)
        assert receipt["task"]==tid and receipt["weights"]==reg["weights"]
        for case in receipt["cases"]:
            env=course.CourseRide(row)
            replay_prefix(env,case["prefix"])
            grid,geometry,local=encode(env.view())
            canvas=np.zeros((SIDE,SIDE),dtype=np.uint8)
            canvas[:grid.shape[0],:grid.shape[1]]=grid
            reward=[r["actual_return"] for r in case["rides"]]
            prior=case["old"]
            greedy=case["greedy"]
            assert len(reward)==len(prior)==8 and greedy==np.argmax(prior)
            assert all((v==0)==(not r["success"]) for v,r in zip(reward,case["rides"],strict=True))
            for k,v in zip(arrays,(canvas,geometry,local,prior,reward,parent,case["index"]),strict=True):
                arrays[k].append(v)
            for counter in (totals,by_kind.setdefault(case["kind"],Counter())):
                counter.update(points=1,rides=8,commands=sum(r["steps"] for r in case["rides"]),
                               correctable=int(reward[greedy]==0 and max(reward)>0),greedy_wins=int(reward[greedy]>0),
                               hopeless_under_greedy_suffix=int(max(reward)==0),all_win=int(min(reward)>0))
    packed={k:np.asarray(v,dtype=t) for (k,v),t in zip(arrays.items(),(np.uint8,np.int16,np.float32,np.float32,np.float32,np.int16,np.int32),strict=True)}
    data=OUT/"train.npz"
    if not data.exists():
        tmp=data.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez_compressed(file,**packed)
        tmp.replace(data)
    else:
        with np.load(data,allow_pickle=False) as copy:
            assert all(np.array_equal(v,copy[k]) for k,v in packed.items())
    course.register(OUT/"data.json",dict(registration=digest(OUT/"data-registration.json"),data=digest(data),
                    totals=totals,by_kind=by_kind,maps=len(tasks),bank="train only"))
    print("Native action returns",dict(totals),flush=True)


if __name__=="__main__":
    main()
