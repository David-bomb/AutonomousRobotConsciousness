"""Independently replay each first-action counterfactual and tabulate its true ceiling."""
from collections import Counter
import json
import sys
from zipfile import ZipFile,ZIP_DEFLATED
from prepare_wave3 import HERE,ROOT,digest,encode,put

sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip


def main():
    rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()[:600]
    src=HERE/"survey/initial-branches"
    counts=Counter();by={}
    for i,line in enumerate(rows):
        r=json.loads(line);entry=json.loads((src/f"{i:05}.json").read_bytes());assert r["geometry"]==entry["geometry"]
        board=Board(r);start=board.start
        legal={a for a,v in enumerate(board.table[start]) if v!=start}
        assert legal==set(map(int,entry["runs"]))
        wins={}
        for key,record in entry["runs"].items():
            a=int(key);trip=Trip(board);moves=bytes.fromhex(record["actions"]);assert moves[0]==a
            for move in moves:trip.step(move)
            assert trip.verdict()["outcome"]==record["outcome"]
            wins[a]=record["outcome"]=="SUCCESS";counts["episodes"]+=1;counts["actions"]+=len(moves)
        base=wins[entry["original"]]
        result=dict(base=int(base),ceiling=int(any(wins.values())),salvage=int(not base and any(wins.values())),
                    at_risk=int(base and not all(wins.values())),all_actions_success=int(all(wins.values())))
        counts.update(result);counts["maps"]+=1
        for k in (r["tier"],r["family"],"F-first" if r["fuel"]<r["health"] else "R-first"):
            by.setdefault(k,Counter()).update(result)
    archive=HERE/"initial-branch-trips.zip"
    files=sorted(src.glob("*.json"));assert len(files)==600
    if not archive.exists():
        tmp=archive.with_suffix(".building")
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=4) as z:
            for p in files:z.write(p,p.name)
        tmp.replace(archive)
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(files) and all(z.read(p.name)==p.read_bytes() for p in files)
    put(HERE/"survey/initial-branch-audit.json",encode(dict(total=counts,groups=by,archive=digest(archive),
        independent=digest(HERE/"verify-wave4/review.py"),source=digest(HERE/"survey/initial_branches.py"))))
    print(dict(counts),flush=True)


if __name__=="__main__":main()
