"""Check late central banks against the previously registered inventories of concurrent workers."""
import gzip
import json
from audit_extra_blocks import locate,verify
from bank_exclusions import fingerprints
from prepare_wave3 import HERE,digest,encode,put


def check(tag,folder,earlier,additional=()):
    blocks=sorted((HERE/folder).glob("block-*.jsonl"))
    previous=json.loads((HERE/("extra-map-separation-"+earlier+".json")).read_bytes())
    names=list(previous["blocks"])
    verify(tag,names+[p.relative_to(HERE).as_posix() for p in blocks])
    excluded=locate("episode-search/paired-parameters/excluded.txt.gz")
    union=set(gzip.decompress(excluded.read_bytes()).decode("ascii").splitlines())
    assert len(union)>=73176
    inputs={excluded.name:digest(excluded)}
    raw=locate("raw-replication/raw-h24/geometry.txt")
    critical=locate("mandatory-descent/critical-fuel/bank-101.jsonl").parent
    sources=[raw,*sorted(critical.glob("bank-*.jsonl")),*sorted(excluded.parent.glob("*-maps.jsonl")),*map(locate,additional)]
    for p in [*sources,*map(locate,names)]:
        union.update(fingerprints(p));inputs[p.parent.name+"/"+p.name]=digest(p)
    before=len(union)
    for p in blocks:
        ids=fingerprints(p);assert len(ids)==100 and ids.isdisjoint(union),p
        union.update(ids)
    put(HERE/folder/"concurrent-separation.json",encode(dict(previous=before,total=len(union),overlap=0,inputs=inputs)))

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    for key in ("tag","folder","earlier"):parser.add_argument(key)
    parser.add_argument("--extra",action="append",default=[])
    args=parser.parse_args();check(args.tag,args.folder,args.earlier,args.extra)
