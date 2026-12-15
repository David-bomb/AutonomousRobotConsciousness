from pathlib import Path
import sys
import torch
from series import (Actor, BlindView, DEV, BASELINE, DIGEST, HERE, G05, MOVES, PortNet,
                    Status, environment, read_rows, save, sha)
from policy_impl import load_policy

torch.manual_seed(7401)
assert sha(G05) == DIGEST[G05]
ref = load_policy(G05)
assert type(ref).__name__ == "GuardedPolicy"
actor = Actor(PortNet(), "H", "cycle")
expected = {"policy_impl":"b39c81692f1b8dfeaa0b6e44706900ff12da2b575e29dade0d3d6c4e238c89c9",
            "direction_base":"d3b03df32a7997ac8f5c56dc60cf50bc413bf0a7a53ae1db1285e40379d324d3",
            "route_base":"5ba8578c5382e425d5068a6c57364ec3c7bb3a99c7bdfa8242a96c6de9cf0fcd"}
modules = {k:Path(sys.modules[k].__file__) for k in expected}
for key,path in modules.items():
    assert path.parent.name == "guarded" and sha(path) == expected[key]
bank = read_rows(DEV)
old = {r["name"]:r for r in read_rows(BASELINE)}
records = []
for i,case in enumerate(bank):
    env = environment(case)
    actions = []
    baseline_actions = []
    while env.status is Status.RUNNING:
        v = BlindView.observe(env.view)
        a = actor.decision(v)[1]
        baseline_actions.append(str(MOVES.index(ref(v))))
        actions.append(str(a))
        if i:
            break
        env.step(MOVES[a])
    records.append(dict(name=case["name"], moves="".join(actions), canonical="".join(baseline_actions),
                        archive=old[case["name"]]["moves"][:len(actions)], status=env.status.name))
save(HERE/"D00.json",dict(modules={k:{"path":str(v),"sha256":sha(v)} for k,v in modules.items()},
     comparisons=records))
assert all(r["moves"] == r["canonical"] == r["archive"] for r in records)
assert records[0]["moves"] == old[bank[0]["name"]]["moves"]
print("D00 matched", len(records), "starts and", len(records[0]["moves"]), "steps.")

