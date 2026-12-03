import argparse
from pathlib import Path
from native import BANKS,HERE,RUNS,base,read,save,sha

def lock():
    sources=[HERE/k for k in ("policy_impl.py","steiner.py","native.py","held.py","check_math.py","hypothesis.md","protocol.md","review-response.md")]
    sources += [HERE.parent/k for k in ("E-0070/policy_impl.py","E-0070/rank.py","E-0039/policy_impl.py","E-0018/policy.py")]
    sources += [base.G/"route_base.py",base.G/"direction_base.py",base.G.parent/"runs/G05-u12.pt"]
    sources += [base.ROOT/"maze"/k for k in ("grid.py","interface.py","memory.py","environment.py","levels.py")]
    save(HERE/"source-lock.json",{str(p):sha(p) for p in sources})

def freeze():
    lock=HERE/"source-lock.json"
    assert all(sha(Path(p))==h for p,h in read(lock).items())
    w=RUNS/"LS03T/model.pt";e=RUNS/"LS04S/episodes.jsonl"
    summary=read(RUNS/"LS04S/summary.json")
    assert sha(w)==summary["weights"] and sha(e)==summary["episodes"]
    save(HERE/"freeze.json",dict(candidate="LS04S",weights=str(w),weights_sha256=sha(w),episodes=str(e),
         episodes_sha256=sha(e),bank=BANKS["dev"][1],source_lock=sha(lock),steps=summary["steps"],success=summary["success"]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("lock","freeze"))
    {"lock":lock,"freeze":freeze}[p.parse_args().phase]()
