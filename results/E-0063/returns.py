"""IV02a: physical backtracking and sign quality on archived dev tapes only."""
from collections import Counter
import importlib.util
from pathlib import Path
import json

from common import DEV,RUN,ROOT,read,sha,start,append,dump
from metrics import metrics


def main():
    out = start("IV02a",63003)
    decoder = ROOT/"results/E-0054/c00-audit/check.py"
    assert sha(decoder)=="b9e2bc5fd53166a6da818ca077906aa9130ab4e144b10df038eec8a11001eb8a"
    spec = importlib.util.spec_from_file_location("fixed_tape_observations",decoder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bank = {r["name"]:r for r in read(DEV)}
    for mode in ("g05","prior","conditional"):
        counts = Counter()
        groups = {"first":[],"revisit":[]}
        for r in read(RUN/"IV02"/f"{mode}.jsonl"):
            states,end = module.decode(bank[r["name"]],r["moves"])
            assert end == (r["status"],r["refuels"],r["repairs"])
            pos = [s.position for s in states]
            seen = {pos[0]}
            visited = {}
            c = Counter(steps=r["steps"],maps=1)
            for i in range(1,len(states)):
                if states[i].moved:
                    c["successful_move"] += 1
                    is_return = pos[i] in seen
                    c["revisit"] += is_return
                    c["immediate_return"] += i>=2 and states[i-1].moved and pos[i]==pos[i-2]
                    visited[i] = is_return
                    seen.add(pos[i])
            counts.update(c)
            append(out/f"{mode}.jsonl",dict(name=r["name"],**c))
            for kind,yes in (("first",False),("revisit",True)):
                events = [e for e in r["diagnostics"] if visited[e["t"]]==yes]
                groups[kind].append(dict(family=r["family"],diagnostics=events))
        dump(out/f"{mode}-summary.json",dict(counts=counts,signs={k:metrics(rows).get("all",{})
                                                              for k,rows in groups.items()}))


if __name__=="__main__":
    main()
