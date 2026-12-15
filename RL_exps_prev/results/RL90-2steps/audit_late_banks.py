"""Match canonical geometry fingerprints across the concurrently registered fresh blocks."""
import json
from itertools import combinations
from bank_exclusions import fingerprints
from prepare_wave3 import HERE,digest,encode,put


def verify():
    families=("observable-lookahead-hold","early-probe-hold","density-worlds-hold","sequential-returns-hold","transfer-banks-70")
    files={};records={}
    for tag in families:
        for path in sorted((HERE/tag).glob("block-*.jsonl")):files[tag+"/"+path.name]=path
    assert len(files)==12
    workers=(("belief-rollout","closed-loop-worlds",("first-geometry.txt","second-geometry.txt","pick-geometry.txt")),
             ("curriculum","hard-terminal",("hold-1-maps.jsonl","hold-2-maps.jsonl","pick-maps.jsonl")),
             ("inpainting","conditioned-layouts",("hold-1.jsonl","hold-2.jsonl","pick.jsonl")),
             ("policy-history","replay-origins",("hold-1.jsonl","hold-2.jsonl","pick.jsonl")))
    def worker_path(study,batch,file):
        local=HERE.parent/("diplom-rl90-"+study)/batch/file
        return local if local.is_file() else HERE/study/batch/file
    for study,batch,names in workers:
        for name in names:files[study+"/"+batch+"/"+name]=worker_path(study,batch,name)
    keys={k:fingerprints(p) for k,p in files.items()}
    for k,p in files.items():
        assert len(keys[k])==100,(k,len(keys[k]))
        records[k]=dict(sha256=digest(p),unique=100)
    for a,b in combinations(keys,2):assert keys[a].isdisjoint(keys[b]),(a,b,keys[a]&keys[b])
    prior=worker_path("belief-rollout","closed-loop-worlds","excluded-before-cold.txt")
    earlier=fingerprints(prior)
    for k in keys:
        overlap=len(earlier&keys[k])
        assert overlap==0,(k,overlap)
        records[k]["in_earlier_inventory"]=overlap
    report=dict(blocks=records,pairwise_comparisons=len(files)*(len(files)-1)//2,pairwise_overlap=0,unique=sum(map(len,keys.values())),
                earlier_inventory=len(earlier),earlier_sha256=digest(prior))
    put(HERE/"late-map-separation.json",encode(report))
    print({k:v["in_earlier_inventory"] for k,v in records.items()},flush=True)


if __name__=="__main__":verify()
