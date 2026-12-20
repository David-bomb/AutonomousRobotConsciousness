"""Reconstruct choices and minibatch permutations from lengths. No CUDA execution or learner restoration."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import random
from generations import require, bind, read, pack, sha, decode
from runtime106 import ROOT, F, SEED, BRANCH, MAN, plan, load_original, digest, pinned, fingerprint, freeze_queue
from check106 import inspect_branch, contents, archive_rows, SavedQueue


def files(name, threshold):
    p=F/"runs"/name/str(threshold)
    return pinned(p/"weights.pt")


def old_r2_state(threshold):
    import torch
    p=F/"recovery-distance-20261211"/"retained"/(BRANCH+"-r2")/str(threshold)/"state.pt"
    with torch.serialization.safe_globals([(SavedQueue,"frontier.FamilySchedule"),random.Random,set]):
        return torch.load(pinned(p),map_location="cpu",weights_only=True)


def validate(engine,tag,rows,log=None):
    """Both the card queue and shuffle RNG are deterministic given wins and trajectory lengths."""
    import torch
    from block_restore import initial_weights
    strict=tag=="strict"
    if strict:
        cuts={f.end["groups"]:(f.receipt["budget"],f) for f in log.frames if f.receipt["closed"]}
    else:
        source=BRANCH+("-r2" if tag=="r2" else "")
        cuts={x["groups"]:(x["threshold"],x) for x in MAN["runs"][source]["closed"]}
    scheduler=engine.schedule(engine.pools,SEED)
    scheduler.begin_block(plan(65536))
    permutations=hashlib.sha256()
    shuffle=random.Random(SEED+1)
    draws=Counter()
    native=set()
    stats={}
    c=u=0
    for i,r in enumerate(rows,1):
        task,kind=scheduler.next()
        draws[kind]+=1
        require(r["group"]==i and (task,kind)==(r["task"],r["kind"]),f"{tag} order {i}")
        require(r["accepted"] and len(r["rides"])==4 and r["wins"]==sum(v["success"] for v in r["rides"]),"Group")
        if r["wins"]<4:
            scheduler.weak.add(task)
        if task in scheduler.keys["native"]:
            native.add(task)
        n=sum(len(v["commands"]) for v in r["rides"])
        c+=n
        u+=2*((n+47)//48)
        require(c==r["commands"] and u==r["updates"],"Batch accounting")
        order=list(range(n))
        for _ in range(2):
            shuffle.shuffle(order)
            permutations.update(pack(order))
        if i not in cuts:
            continue
        b,ref=cuts[i]
        signature=dict(queue=fingerprint(freeze_queue(scheduler)),shuffle=fingerprint(shuffle.getstate()))
        result=dict(groups=i,commands=c,updates=u,distinct_native=len(native),draws=dict(draws),
            order=permutations.hexdigest(),predicted=signature)
        if strict:
            state=decode((ref.folder/"state.pt").read_bytes(),ref.receipt)
            queue=state["queue"]
            rng=state["rng"]
            rnd=(rng["shuffle"],rng["cpu"],rng["gpu"])
            frozen=state["net"]
        else:
            wp=files(source,b)
            require(digest(wp)==ref["weights"] and (c,u)==(ref["commands"],ref["updates"]),"Legacy weights/budget")
            frozen=torch.load(wp,map_location="cpu",weights_only=True)["state"]
            if tag=="r2":
                state=old_r2_state(b)
                queue=freeze_queue(state["schedule"])
                rnd=(state["rng"],state["cpu"],state["cuda"])
        result["tensors"]=initial_weights(frozen)
        if strict or tag=="r2":
            require(initial_weights(state["net"])==result["tensors"],"Saved tensors")
            observed=dict(queue=fingerprint(queue),shuffle=fingerprint(rnd[0]))
            result.update(observed=observed,matches={k:observed[k]==v for k,v in signature.items()},
                       cpu=fingerprint(rnd[1]),gpu=fingerprint(rnd[2]),adam=fingerprint(state["adam"]))
        stats[b]=result
    require(len(stats)==len(cuts),"Incomplete trajectory")
    return stats


def compare(x,y,sx,sy):
    left,right=set(),set()
    first={}
    counts=Counter()
    for a,b in zip(x,y):
        i=a["group"]
        pair=(a["kind"],b["kind"])
        typ="retry" if "retry" in pair else "ordinary"
        counts[typ]+=1
        if a["task"]!=b["task"]:
            counts[typ+"_different"]+=1
            first.setdefault("task",dict(group=i,kinds=pair,tasks=[a["task"],b["task"]],
                candidates_before=[len(left),len(right)],exclusive_before=[len(left-right),len(right-left)]))
        if a["mean_loss"]!=b["mean_loss"]:
            first.setdefault("loss",dict(group=i,values=[a["mean_loss"],b["mean_loss"]]))
        if a["wins"]!=b["wins"]:
            first.setdefault("wins",dict(group=i,values=[a["wins"],b["wins"]]))
        for s,r in ((left,a),(right,b)):
            if r["kind"]=="retry":
                require(r["task"] in s,"Missing weak task")
                s.remove(r["task"])
            if r["wins"]<4:
                s.add(r["task"])
        if left!=right and "weak" not in first:
            first["weak"]=dict(group=i,wins=[a["wins"],b["wins"]],tasks=[a["task"],b["task"]])
    eq={b:{k:sx[b][k]==sy[b][k] for k in ("tensors","order","commands","groups","updates","adam","cpu","gpu","observed")
           if k in sx[b] and k in sy[b]} for b in sorted(set(sx)&set(sy))}
    return dict(first=first,aligned_counts=counts,same_at_budget=eq)


def main(history):
    engine=load_original()
    import torch
    torch.set_num_threads(1)
    raw={n:archive_rows(n) for n in ("first","r2")}
    summaries={n:validate(engine,n,tape) for n,tape in raw.items()}
    heads=None
    if not history:
        proof=read(ROOT/"verification.json")
        log=inspect_branch("A")
        heads=proof["heads"]
        require(heads[0]==log.frames[-1].key and proof["exact_all_recorded_states"],"Bound strict pair")
        raw["strict"]=list(contents(log))
        summaries["strict"]=validate(engine,"strict",raw["strict"],log)
        require(all(all(k["matches"].values()) for k in summaries["strict"].values()),"Strict permutation or schedule mismatch")
    pairs={}
    for i,n in enumerate(raw):
        for m in list(raw)[i+1:]:
            pairs[n+"_"+m]=compare(raw[n],raw[m],summaries[n],summaries[m])
    out=dict(by=digest(Path(__file__)),heads=heads,states=summaries,comparisons=pairs,
             scope="Reconstructed, not recorded, permutations. Original first run has no verified optimizer or RNG snapshots. Matching queue and shuffle are partial checks only.")
    bind(ROOT/("order-history.json" if history else "order.json"),out)
    print({k:v["aligned_counts"] for k,v in pairs.items()})
    print({n:[k for k,t in s.items() if not all(t.get("matches",{}).values())] for n,s in summaries.items()})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--history",action="store_true")
    main(cli.parse_args().history)
