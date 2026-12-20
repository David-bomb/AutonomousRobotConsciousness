"""Fault injection only in temporary copies of two closed strict budgets. No network updates."""
from pathlib import Path
import tempfile
from generations import Store, read, require, bind, sha, pack, encode, decode, parts
from runtime106 import ROOT, digest
from check106 import inspect_branch, TRAIN, BUDGETS


def check():
    import torch
    torch.set_num_threads(1)
    first,second=BUDGETS[:2]
    source=inspect_branch("A",second)
    end=source.frames[-1]
    near=source.frames[-2]
    early,=[f for f in source.frames if f.receipt["closed"] and f.receipt["budget"]==first]
    folder=ROOT/"test-copies"
    results={}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        target=Path(temp).resolve()
        require(target.parent==folder.resolve(),"Test location")
        def store():
            return Store(target,"A",digest(TRAIN),BUDGETS)
        def write(p,body):
            require(target in p.resolve().parents,"Only mutate a disposable copy")
            p.write_bytes(body)
        for frame in source.frames[:-1]:
            dest=target/frame.folder.name
            dest.mkdir()
            for fn in ("state.pt","COMMIT","receipt.json","groups.jsonl"):
                write(dest/fn,(frame.folder/fn).read_bytes())
        def restore(case,expected,b=None):
            calls=[]
            log=store()
            try:
                log.restore(lambda state:calls.append(parts(state)),b)
            except ValueError:
                if expected is not None:
                    raise
            require(calls==([] if expected is None else [expected.receipt["parts"]]),case)
            results[case]=dict(applications=len(calls),commands=expected.end["commands"] if expected else None,
                               rejected=len(log.rejected))
            return log
        s=restore("prior",near)
        restore("exact_earlier",early,first)
        restore("unpublished_budget",None,second)
        tape=(end.folder/"groups.jsonl").read_bytes()
        for when in ("groups.jsonl","state.pt","receipt.json","COMMIT"):
            try:
                s.commit(end.state,tape,second,interrupt=when)
                raise AssertionError("Expected stop")
            except InterruptedError:
                pass
            s=restore("after_"+when,end if when=="COMMIT" else near)
        last=s.frames[-1]
        restore("earlier_after_later",early,first)
        body={n:(last.folder/n).read_bytes() for n in ("state.pt","COMMIT","receipt.json","groups.jsonl")}
        def update(**kw):
            for fn,blob in {**body,**kw}.items():
                write(last.folder/fn,blob)
        for fn,blob in body.items():
            update(**{fn:blob[:len(blob)//2]})
            restore("truncated_"+fn,near)
        prev=decode((early.folder/"state.pt").read_bytes(),early.receipt)
        for name in ("net","adam","rng","queue","counters"):
            require(parts(prev)[name]!=parts(end.state)[name],"Uninformative mutation")
            change=encode({**end.state,name:prev[name]})
            r=pack(dict(last.receipt,file=sha(change)))
            update(**{"state.pt":change,"receipt.json":r,"COMMIT":sha(r).encode()})
            restore("mixed_"+name,near)
            if name=="adam":
                restore("wrong_adam_exact_later",None,second)
        changed=tape
        pos=changed.index(b'"commands":"')+len(b'"commands":"')
        changed=changed[:pos]+(b"0" if changed[pos:pos+1]!=b"0" else b"1")+changed[pos+1:]
        require(tape!=changed,"Need changed move")
        r=pack(dict(last.receipt,segment=sha(changed)))
        update(**{"groups.jsonl":changed,"receipt.json":r,"COMMIT":sha(r).encode()})
        restore("move_different_prefix",near)
        update()
        restore("repaired_copy",end,second)
    out=dict(by=digest(Path(__file__)),generation=digest(ROOT/"generations.py"),source=end.key,
             controls={"earlier":early.end,"prior":near.end,"later":end.end},cases=results,
             scope="Disposable real states, verify before callback. Live CUDA continuation is evaluated separately in B.")
    bind(ROOT/"checks/copies.json",out)
    print(len(results),"checked",out["controls"])


if __name__=="__main__":
    check()
