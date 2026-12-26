from common import HERE,LAB,read,write,sha
from pathlib import Path
import json,importlib,gzip
def main():
    pr=LAB/"projects";central=pr/"diplom-rl90";base=pr/"diplom-rl90-service-options/duration/excluded.txt"
    receipt=central/"extra-map-separation-composition.json";doc=read(receipt);known=set(base.read_text().splitlines());sources={}
    for key,mark in doc["blocks"].items():
        prefix,name=key.split("/",1);p=central/key if prefix.endswith("-hold") or prefix.startswith("transfer-banks-") else pr/("diplom-rl90-"+prefix)/name
        assert sha(p)==mark["sha256"],p;keys={json.loads(line)["geometry"] for line in p.read_bytes().splitlines()};assert len(keys)==mark["unique"]
        known|=keys;sources[key]=mark["sha256"]
    other=pr/"diplom-rl90-episode-search/paired-parameters"; gz=other/"excluded.txt.gz"
    with gzip.open(gz,"rt",encoding="utf8") as f:known.update(s.strip() for s in f if s.strip())
    sources[str(gz)]=sha(gz)
    for p in sorted(other.glob("*-maps.jsonl")):
        known.update(json.loads(line)["geometry"] for line in p.read_bytes().splitlines());sources[str(p)]=sha(p)
    later=pr/"diplom-rl90-raw-replication/raw-h24/geometry.txt";late_keys=set(later.read_text().splitlines())
    assert len(late_keys)==600 and all(len(x)==64 for x in late_keys);known|=late_keys;sources[str(later)]=sha(later)
    assert len(known)>=doc["total_unique"];initial=len(known);fp=HERE/"excluded.txt";fp.write_bytes(("\n".join(sorted(known))+"\n").encode())
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps");result={}
    for i in [101,102,103,*range(201,241)]:
        seed=893354000+i;gen.SEED=seed;rs=list(gen.generate(known));keys={r["geometry"] for r in rs};assert len(keys)==100 and keys.isdisjoint(known);known|=keys
        for r in rs:r["name"]=f"critical-{seed}-"+r["name"]
        data=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rs);p=HERE/f"bank-{i}.jsonl"
        if p.exists():assert p.read_bytes()==data
        else:p.write_bytes(data)
        tiers={t:sum(r["tier"]==t for r in rs) for t in ("H1","H2","H3","H4")};assert set(tiers.values())=={25}
        result[str(i)]=dict(seed=seed,sha=sha(p),tiers=tiers)
    write(HERE/"banks.json",dict(banks=result,excluded=initial,excluded_sha=sha(fp),receipts=[sha(base),sha(receipt),doc["previous_receipt"]],
                                 registered_sources=sources,generator=sha(Path(gen.__file__))))
    print("banks",initial,len(known),flush=True)
if __name__=="__main__":main()
