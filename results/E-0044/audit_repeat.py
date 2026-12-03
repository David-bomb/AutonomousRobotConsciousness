"""Verify independent recollection without feeding the archived attempt into training."""
import gzip
import hashlib
import json
import pickle
from run import OUT,sha,readlines,save

def main():
    old=OUT.parent
    assert (OUT/"JM01b-complete.json").is_file()
    first=readlines(old/"JM01-trips.jsonl"); second=readlines(OUT/"JM01b-trips.jsonl")
    assert len(first)==len(second)==3660 and first==second
    assert (old/"JM00-dev.jsonl").read_bytes()==(OUT/"JM00b-dev.jsonl").read_bytes()
    assert (old/"split.json").read_bytes()==(OUT/"split.json").read_bytes()
    total=0;books=0
    digest=hashlib.sha256()
    for rec in readlines(OUT/"JM01b-shards.jsonl"):
        b=OUT/rec["file"];a=old/b.name.replace("JM01b-","JM01-")
        with gzip.open(a,"rb") as f: samples_a=pickle.load(f)
        with gzip.open(b,"rb") as f: samples_b=pickle.load(f)
        assert samples_a==samples_b,b.name
        # Gzip headers include filenames and collection times. Hash logical view records instead.
        for r,views in samples_b:
            books+=1;total+=len(views)
            for i,v in views:
                line=[r["name"],i,v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,
                      v.last_move.name if v.last_move else None,v.moved]
                digest.update(json.dumps(line,separators=(",",":")).encode()+b"\n")
    save("repeat-audit.json",dict(split_sha=sha(OUT/"split.json"),trace_sha=sha(OUT/"JM00b-dev.jsonl"),
         matches_dev=100,matches_train=books,matches_snapshots=total,logical_snapshot_sha=digest.hexdigest(),
         train_trace_sha=sha(OUT/"JM01b-trips.jsonl"),train_source_for_all_scored_learning=str(OUT)))
    print("repeat",books,total)

if __name__=="__main__": main()
