"""Check the two new banks against other workers' contemporaneous registered inventories."""
import gzip
import json
from audit_extra_blocks import verify
from bank_exclusions import fingerprints
from prepare_wave3 import HERE,digest,encode,put


def main():
    folder=HERE/"composition-hold"
    old=json.loads((HERE/"extra-map-separation-necessary-order.json").read_bytes())
    worker=HERE.parent/"diplom-rl90-episode-search/paired-parameters"
    names=["episode-search/paired-parameters/"+n+"-maps.jsonl" for n in ("hold-1","hold-2","pick")]
    fresh=["composition-hold/block-1.jsonl","composition-hold/block-2.jsonl"]
    verify("composition",[*old["blocks"],*names,*fresh])
    excluded=worker/"excluded.txt.gz"
    union=set(gzip.decompress(excluded.read_bytes()).decode("ascii").splitlines())
    assert len(union)>=73176
    extra={excluded.name:digest(excluded)}
    for path in sorted(worker.glob("*-maps.jsonl")):
        union.update(fingerprints(path));extra[path.name]=digest(path)
    before=len(union)
    for name in fresh:
        keys=fingerprints(HERE/name);assert len(keys)==100 and keys.isdisjoint(union)
        union.update(keys)
    put(folder/"concurrent-separation.json",encode(dict(previous=before,total=len(union),extra=extra,overlap=0)))


if __name__=="__main__":main()
