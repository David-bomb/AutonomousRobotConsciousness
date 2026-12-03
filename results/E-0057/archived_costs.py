"""GR01a: read saved commands, compare planner scores at identical snapshots."""
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np

from policy_impl import HERE, ROOT
from grammar import fit, select, first_costs
from run import DEV, RUN, read, sha, dump, append


def main():
    out = RUN/"GR01a"
    out.mkdir(exist_ok=False)
    tape_path = RUN/"GR01/structured.jsonl"
    other_path = RUN/"GR01/independent.jsonl"
    decoder = ROOT/"results/E-0054/c00-audit/check.py"
    dump(out/"inputs.json",{p.name:sha(p) for p in (tape_path,other_path,DEV,decoder,Path(__file__),HERE/"grammar.py")})
    spec = importlib.util.spec_from_file_location("e54_fixed_tapes",decoder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bank = {r["name"]:r for r in read(DEV)}
    matched = {r["name"]:r for r in read(other_path)}
    counts = Counter()
    peak = 0.
    for row in read(tape_path):
        name = row["name"]
        assert row["moves"]==matched[name]["moves"]
        states,_ = module.decode(bank[name],row["moves"])
        stats = Counter()
        max_diff = 0.
        for event in row["events"]:
            v = states[event["t"]]
            x,y = v.position
            goal = x+v.dx,y+v.dy
            motif = select(fit(v.memory,goal),v.position)
            assert motif.kind==event["kind"]
            l,legal = first_costs(v,goal,motif,False)
            r,legal2 = first_costs(v,goal,motif,True)
            assert np.array_equal(legal,legal2)
            if not legal.any():
                stats["no_legal"] += 1
                continue
            l,r = l[:,legal],r[:,legal]
            diff = float(np.abs(l.mean(0)-r.mean(0)).max())
            stats["changed_vector"] += int(np.any(np.abs(l-r)>1e-6))
            stats["changed_mean"] += int(diff>1e-6)
            stats["changed_unique_minimum"] += int(
                np.count_nonzero(l.mean(0)==l.mean(0).min())==1 and
                np.count_nonzero(r.mean(0)==r.mean(0).min())==1 and l.mean(0).argmin()!=r.mean(0).argmin())
            max_diff = max(max_diff,diff)
        stats["active_steps"] = len(row["events"])
        stats["maps_changed_mean"] = int(stats["changed_mean"]>0)
        stats["maps_changed_vector"] = int(stats["changed_vector"]>0)
        counts.update(stats)
        peak = max(peak,max_diff)
        append(out/"maps.jsonl",dict(name=name,**stats,max_mean_difference=max_diff))
    dump(out/"summary.json",dict(**counts,max_mean_difference=peak))


if __name__=="__main__":
    main()
