"""Independent, gated inspection of a completed stage before any later runs."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from core107 import H,D,MAN,engine,verify,digest,bind,decode,read,check,SPLIT,pinned,SEED,ZIP
from fitting107 import Stream,registered,W_NAMES,A_NAMES,CHUNK,WIDTH
from store107 import Store,accepted_w
from assess107 import measure,contrasts


def inspect(label,reg):
    from cuda_profile import fingerprint
    stream=Stream(label,arrays=False)
    if stream.extra:
        origin,wstate=accepted_w(stream)
    else:origin=None
    log=Store(stream,origin)
    last=log.recover()
    head=log.frames[-1][0]
    done=read(log.root.parent/"closed.json")
    check(done==dict(registration=reg,label=label,last=stream.budgets[-1],key=head,parent=origin[0] if origin else None),"Not fully confirmed")
    hist=MAN["historical"]["A26" if stream.extra else "W28"]
    retained=decode(pinned(D/hist["state"]).read_bytes())
    check(retained["step"]==last["step"]==hist["state_step"],"Historical budget")
    rng_equal=last["rng"]==retained["rng"]
    if stream.native=="native-old":
        check(rng_equal,"Old sampling failed to reach registered historical RNG")
    state_matches={k:fingerprint(last[k])==fingerprint(retained[k]) for k in ("net","adam","rng","sum_loss")}
    result=dict(head=head,parent=origin[0] if origin else None,start=stream.start,last=last["step"],generations=len(log.frames),
                rejected=log.rejected,initial_parts=log.frames[0][1]["parts"],matching_historical_final_components=state_matches,
                budgets={},updates=last["step"]-stream.start,examples=(last["step"]-stream.start)*WIDTH)
    coverage=np.zeros(stream.n,dtype=np.bool_)
    extra=np.zeros(int(stream.offsets[-1]) if stream.extra else 0,dtype=np.bool_)
    prefix=hashlib.sha256()
    native=hashlib.sha256()
    goals=hashlib.sha256()
    selected={}
    seen=0
    for key,r,folder in log.frames[1:]:
        data=(folder/"draws.bin").read_bytes()
        idx=np.frombuffer(data,dtype="<i8").reshape(CHUNK,WIDTH)
        base=idx[:,:48] if stream.extra else idx
        native.update(base.tobytes())
        coverage[base]=True
        if stream.extra:
            aux=idx[:,48:]-stream.n
            goals.update(aux.tobytes())
            extra[aux]=True
        prefix.update(data)
        seen+=idx.size
        check(prefix.hexdigest()==r["prefix"],"Tape")
        if not r["closed"]:continue
        step=r["step"]
        ct=decode((folder/"state.pt").read_bytes())
        checkpoint=hist["snapshots"][str(step)]
        archived=decode(pinned(D/checkpoint["path"]/"weights.pt").read_bytes())["state"]
        changed=[n for n in archived if fingerprint(archived[n])!=fingerprint(ct["net"][n])]
        old_loss=read(pinned(D/checkpoint["path"]/"summary.json"))["mean_loss"]
        info=dict(key=key,state=r["state"],parts=r["parts"],draws=r["prefix"],base_draws=native.hexdigest(),
             auxiliary_draws=goals.hexdigest() if stream.extra else None,updates=step-stream.start,
             examples=seen,distinct_native_rows=int(coverage.sum()),distinct_goal_rows=int(extra.sum()),
             mean_loss=ct["sum_loss"]/step,archived_mean_loss=old_loss,changed_tensors=changed,
             phase_mean_loss=(ct["sum_loss"]-(wstate["sum_loss"] if stream.extra else 0.))/(step-stream.start))
        result["budgets"][str(step)]=info
        selected[step]=(key,r,folder)
    check(list(selected)==list(stream.budgets) and seen==result["examples"],"Work")
    print("verified",label,len(log.frames),last["step"],state_matches,flush=True)
    return result,selected

def main(stage):
    check(verify()["archive"]==ZIP,"Archive")
    torch,course,policy=engine(cuda=True)
    reg=registered()
    labels=W_NAMES if stage=="W" else A_NAMES
    branches={}
    snapshots={}
    for label in labels:
        branches[label],snapshots[label]=inspect(label,reg)
    if stage=="W":
        check(branches["W-old"]["initial_parts"]==branches["W-new"]["initial_parts"],"D25 mismatch")
    else:
        for bank in ("old","new"):
            a,b=[branches[f"A-{bank}-{goal}"] for goal in ("old","new")]
            check(a["parent"]==b["parent"] and a["initial_parts"]==b["initial_parts"],"Unequal starts")
            for step,row in a["budgets"].items():
                other=b["budgets"][step]
                check(row["base_draws"]==other["base_draws"] and row["parts"]["rng"]==other["parts"]["rng"],"Changed native sample")
    dev=course.assess_rows("dev")
    ids=[r["name"] for r in dev]
    scores={label:{} for label in labels}
    paired={}
    for step in snapshots[labels[0]]:
        outcomes={}
        for label in labels:
            rec,panel=measure(torch,course,policy,label,snapshots[label][step],dev)
            scores[label][str(step)]=rec
            outcomes[label]=panel
            print("dev",label,step,rec["successes"],flush=True)
        paired[str(step)]=contrasts(stage,outcomes,ids)
    result=dict(registration=reg,dev=digest(pinned(SPLIT)),scores=scores,comparisons=paired)
    receipt=bind(H/(stage+"-dev.json"),result)
    bind(H/(stage+"-checked.json"),dict(verified=True,stage=stage,registration=reg,dev=receipt,
        branches=branches,total_updates=sum(r["updates"] for r in branches.values()),
        examples=sum(r["examples"] for r in branches.values())))
    print("verified stage",stage,receipt,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["W","A"])
    main(cli.parse_args().stage)
