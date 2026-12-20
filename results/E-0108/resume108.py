"""E-0108 recovery revision. Preserve hashes of the original registered training program."""
import argparse
from collections import Counter
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import train108
from core108 import I,SEED,BR,STEPS,read,sha,pack,digest,engine,config,thaw,check,bind,decode,Store,fingerprint,normalize
from train108 import TR,LABELS,registration
install_original=train108.restore

def load_queue(e,raw,cfg):
    # RetrySchedule.__init__ does not create variant. Derive it from the pinned contract first.
    prototype=e.schedule(e.pools,SEED)
    prototype.begin_block(cfg)
    for k in ("variant","decision","family","choices","keys"):
        check(raw.get(k)==getattr(prototype,k),"Incompatible "+k)
    check(set(raw["rng"])==set(prototype.rng),"RNG set")
    # Delegate field and fingerprint checks. Never mutate the decoded source by taking a step.
    prepared=SimpleNamespace(pools=e.pools,schedule=lambda pools,seed:prototype)
    return thaw(prepared,copy.deepcopy(raw))

def restore(e,l,state,tag,arm,budget):
    cfg=config(tag,arm,budget)
    with patch.object(train108,"thaw",lambda env,raw:load_queue(env,raw,cfg)):
        return install_original(e,l,state)

def resume(label):
    tag,arm=label.split("-")
    def install(e,l,state):
        c=state["counters"]["commands"]
        budget=next((v for v in STEPS[tag] if c<v),STEPS[tag][-1])
        return restore(e,l,state,tag,arm,budget)
    check(not (I/"runs"/label/"closed.json").exists(),"Already closed")
    with patch.object(train108,"restore",install):
        train108.run(label,True)

def audit():
    e=engine(False)
    check(pack(registration())==TR.read_bytes(),"Plan")
    results={}
    negatives={}
    for label in LABELS:
        tag,arm=label.split("-")
        root=I/"runs"/label
        log=Store(root/"generations",label,digest(TR),STEPS[tag])
        head=log.recover()
        check(not log.rejected and head.key==read(root/"closed.json")["key"],"Ledger")
        stats=Counter()
        for f in log.frames:
            raw=decode((f.folder/"state.pt").read_bytes(),f.receipt)["queue"]
            cfg=config(tag,arm,f.receipt["budget"])
            q=e.schedule(e.pools,SEED)
            check(set(raw)-set(vars(q))=={"variant"} and set(vars(q))<=set(raw) and q.keys==raw["keys"] and
                q.family==raw["family"],"Unexpected schema change")
            try:thaw(e,raw)
            except ValueError as ex:
                check(str(ex)=="Scheduler","Different failure")
                stats["old_refusal"]+=1
            q=load_queue(e,raw,cfg)
            check(fingerprint(normalize(q))==f.receipt["parts"]["queue"],"Queue")
            stats["restored"]+=1
            q.next()
            check(fingerprint(raw)==f.receipt["parts"]["queue"],"Mutated source")
        check(stats["old_refusal"]==stats["restored"]==len(log.frames),"Counts")
        for field in ("variant","decision","rng","choices","i"):
            broken=copy.deepcopy(raw)
            if field in ("i","rng"):del broken[field]
            else:broken[field]="other"
            try:load_queue(e,broken,cfg)
            except (KeyError,ValueError):stats["negative"]+=1
            else:raise ValueError("Invalid queue accepted")
        results[label]=dict(**stats,head=head.key)
        print(label,stats,flush=True)
    bind(I/"recovery.json",dict(script=digest(Path(__file__)),registration=digest(TR),runs=results,
        error="Pre-initialization RetrySchedule lacks variant. Old E-0108 thaw rejects all observed queues before model installation.",
        prior="Original programs remain pinned for verification. E-0106 FamilySchedule has a distinct loader; E-0107 preparation uses NumPy.",
        repair="Initialize using registered course, check identity and RNG keys, round-trip whole queue, isolate decoded state, then original full installer."))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--resume",choices=LABELS)
    opt=cli.parse_args()
    if opt.resume:resume(opt.resume)
    else:audit()
