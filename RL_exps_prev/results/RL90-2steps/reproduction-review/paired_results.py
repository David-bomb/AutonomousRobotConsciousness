"""Pair new native final episodes with archived results using identities and starting resources."""
import argparse
from collections import Counter
import json
from pathlib import Path


BANKS=("dev","I","II","III")


def read(path):
    return json.loads(path.read_bytes())


def load(folder):
    rows=read(folder/"episodes.json")
    summary=read(folder/"summary.json")["banks"]
    by_key={(r["split"],r["id"]):r for r in rows}
    if len(rows)!=400 or len(by_key)!=400:
        raise ValueError(f"Expected 400 distinct starts in {folder}")
    for bank in BANKS:
        series=[r for r in rows if r["split"]==bank]
        count=Counter(r["final"]["outcome"] for r in series)
        if len(series)!=100 or summary[bank]["success"]!=count["SUCCESS"] or summary[bank]["outcomes"]!=count:
            raise ValueError(f"Summary does not match the episodes in {folder}/{bank}")
    return by_key


def pair(archive,fresh):
    old=load(archive)
    new=load(fresh)
    if new.keys()!=old.keys():raise ValueError("Different map IDs")
    banks={}
    for bank in BANKS:
        gains=[];losses=[];moved=[];terminal=[];old_success=0;new_success=0
        for key in sorted(k for k in new if k[0]==bank):
            a,b=old[key],new[key]
            if any(a[n]!=b[n] for n in ("initial","tier","geometry")):
                raise ValueError(f"Different start for {key}")
            left=a["final"]["outcome"]=="SUCCESS";right=b["final"]["outcome"]=="SUCCESS"
            old_success+=left;new_success+=right
            if right and not left:gains.append(key[1])
            if left and not right:losses.append(key[1])
            if a["actions_sha256"]!=b["actions_sha256"]:moved.append(key[1])
            if a["final"]!=b["final"]:terminal.append(key[1])
        if old_success+len(gains)-len(losses)!=new_success:raise ValueError(bank)
        banks[bank]=dict(old=old_success,new=new_success,gained=gains,lost=losses,
                         changed_action_sequence=moved,changed_terminal_state=terminal)
    return banks


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for option in ("archive","fresh","output"):cli.add_argument(option,type=Path)
    args=cli.parse_args()
    result=pair(args.archive,args.fresh)
    data=(json.dumps(result,indent=2)+"\n").encode()
    if args.output.exists() and args.output.read_bytes()!=data:raise ValueError("Existing comparison differs")
    args.output.write_bytes(data)
    print([(name,row["old"],row["new"]) for name,row in result.items()])
