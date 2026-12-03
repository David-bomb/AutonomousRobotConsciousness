"""Freeze the original author-selected head and the reference before the first episode."""
import json
from pathlib import Path

from repeat_dev import BANK_HASH, DEV, HERE, ROOT, sha


def main():
    runs = HERE.parent/"runs"
    run = runs/"RG03D"
    result = json.loads((run/"result.json").read_bytes())
    handoff = json.loads((HERE.parent/"handoff.json").read_bytes())
    opts = ("initial", "final")
    all_refs = {s: [json.loads(x) for x in (run/f"J-{s}.jsonl").read_bytes().splitlines()] for s in opts}
    assert all(len(rr)==100 for rr in all_refs.values())
    choice = max(opts,key=lambda s: (sum(r["success"] for r in all_refs[s]),
                                     -sum(r["steps"] for r in all_refs[s] if r["success"])))
    assert result["selected"]==choice
    weights = runs/f"RG02t-J/{choice}.pt"
    ref = run/f"J-{choice}.jsonl"
    assert result["sha"]==sha(weights)==sha(run/"selected.pt")
    assert handoff["selected"]==choice and handoff["weights_sha"]==result["sha"] and handoff["trace_sha"]==sha(ref)
    assert sha(DEV)==BANK_HASH
    files = [weights,ref,run/"result.json",run/"selected.pt",HERE.parent/"handoff.json",DEV,Path(__file__).resolve(),HERE/"repeat_dev.py"]
    sources = {
        "E-0088": ["actor88.py","grammar88.py","rings.cpp","rings88.dll","protocol.md"],
        "E-0073": ["actor73.py","sampler.py","growth73.dll"],
        "E-0065": ["tree.py","policy_impl.py"],
        "E-0038": ["exits.py"],
        "E-0021/conditional/guarded": ["policy_impl.py","route_base.py","direction_base.py"],
        "E-0021/conditional/runs": ["G05-u12.pt"],
        "E-0018": ["policy.py"],
    }
    files.extend(ROOT/"results"/folder/s for folder,src in sources.items() for s in src)
    files.extend(ROOT/"maze"/s for s in ["environment.py","grid.py","interface.py","levels.py","memory.py"])
    pin = {str(p):sha(p) for p in files}
    for path in files:
        rel=path.relative_to(ROOT).as_posix()
        if rel in handoff["sha256"]:
            assert handoff["sha256"][rel]==pin[str(path)]
    author_inputs=json.loads((run/"inputs.json").read_bytes())
    for name in ("actor88.py","grammar88.py","rings88.dll","rings.cpp"):
        assert pin[str(HERE.parent/name)]==author_inputs["files"][name]
    assert pin[str(ROOT/"results/E-0021/conditional/runs/G05-u12.pt")]=="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"
    out = HERE/"V88-REPLAY-1"
    out.mkdir(exist_ok=True)
    fields = {k:k for k in ("name","family","moves","status","steps","success","refuels","repairs")}
    with (out/"pins.json").open("x",encoding="utf-8") as f:
        json.dump({"arm":"J","choice":choice,"public_entry":"actor88.load_policy",
                   "weights":str(weights),"reference":str(ref),"fields":fields,"files":pin},f,indent=2)
    print("Frozen J-"+choice,sha(weights),sha(ref))


if __name__=="__main__":
    main()
