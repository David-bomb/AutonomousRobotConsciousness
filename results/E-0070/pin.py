import argparse
from pathlib import Path
from native import BANKS, HERE, RUNS, base, read, save, sha

def lock():
    files=[HERE/"policy_impl.py",HERE/"rank.py",HERE/"native.py",HERE/"check_rank.py",HERE/"protocol.md",
           HERE/"hypothesis.md",HERE/"review-response.md",HERE.parent/"E-0039/policy_impl.py",
           HERE.parent/"E-0018/policy.py",base.G/"route_base.py",base.G/"direction_base.py",
           base.G.parent/"runs/G05-u12.pt"]
    files += [base.ROOT/"maze"/name for name in ("environment.py","grid.py","interface.py","memory.py","levels.py")]
    save(HERE/"actor-lock.json",{str(f):sha(f) for f in files})
def freeze():
    pins=read(HERE/"actor-lock.json")
    assert all(sha(Path(path))==h for path,h in pins.items())
    weight=RUNS/"DP02T/model.pt"; trace=RUNS/"DP03D/episodes.jsonl"
    summary=read(RUNS/"DP03D/summary.json")
    data=dict(phase="DP03D",mode="D",actor=str(HERE/"policy_impl.py"),weights=str(weight),
            weights_sha256=sha(weight),dev=BANKS["dev"][1],trace=str(trace),trace_sha256=sha(trace),
            lock=sha(HERE/"actor-lock.json"),success=summary["success"],steps=summary["steps"])
    assert data["weights_sha256"]==summary["weights"] and data["trace_sha256"]==summary["episodes"]
    save(HERE/"freeze.json",data)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("lock","freeze"))
    {"lock":lock,"freeze":freeze}[p.parse_args().phase]()
