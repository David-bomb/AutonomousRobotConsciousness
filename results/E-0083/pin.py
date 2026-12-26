import argparse
from pathlib import Path
from native import BANKS,HERE,RUNS,base,read,save,sha

def lock():
    sources=[HERE/k for k in ("policy_impl.py","bridge_model.py","bridges.cpp","bridges.dll","build.cmd","native.py","held.py","check_math.py","hypothesis.md","protocol.md","review-response.md")]
    sources += [HERE.parent/k for k in ("E-0027/rooms.cpp","E-0020/posterior/worlds.cpp","E-0021/gating/policy_impl.py","E-0021/gating/runs/H11-r1/tau-90.pt","E-0021/barriers/policy_impl.py","E-0021/barriers/structures.py","E-0020/itinerary/policy_impl.py","E-0070/policy_impl.py","E-0070/rank.py","E-0039/policy_impl.py","E-0018/policy.py")]
    sources += [base.G/"route_base.py",base.G/"direction_base.py",base.G.parent/"runs/G05-u12.pt"]
    sources += [base.ROOT/"maze"/k for k in ("grid.py","interface.py","memory.py","environment.py","levels.py")]
    save(HERE/"source-lock.json",{str(p):sha(p) for p in sources})

def freeze():
    lock=HERE/"source-lock.json"
    assert all(sha(Path(p))==h for p,h in read(lock).items())
    w=RUNS/"RB02T/model.pt";e=RUNS/"RB05J/episodes.jsonl"
    summary=read(RUNS/"RB05J/summary.json")
    assert sha(w)==summary["weights"] and sha(e)==summary["episodes"]
    save(HERE/"freeze.json",dict(candidate="RB05J",weights=str(w),weights_sha256=sha(w),episodes=str(e),
         episodes_sha256=sha(e),bank=BANKS["dev"][1],source_lock=sha(lock),steps=summary["steps"],success=summary["success"]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("lock","freeze"))
    {"lock":lock,"freeze":freeze}[p.parse_args().phase]()

