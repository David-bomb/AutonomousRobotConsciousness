from common import HERE,LAB,SOURCE,SEEDS,read,write,sha
import itertools,importlib,json
def main():
    prior=LAB/"projects/diplom-rl90-capacity-filter/paired-history"
    more=LAB/"projects/diplom-rl90-reverse-gauge/reverse-choice"
    dst=HERE/"excluded.txt";known=set((prior/"excluded.txt").read_text().splitlines());sources={}
    for p in [*(prior/n for n in ("hold-1.jsonl","hold-2.jsonl","causal.jsonl")),*(more/n for n in ("pick-maps.jsonl","hold-1-maps.jsonl","hold-2-maps.jsonl"))]:
        keys={json.loads(line)["geometry"] for line in p.read_bytes().splitlines()};known|=keys;sources[str(p)]=[sha(p),len(keys)]
    training=[];seen=set()
    with SOURCE.open(encoding="utf8") as f:
        for i,s in enumerate(itertools.islice(f,6000,10000),6000):
            r=json.loads(s);g=r["geometry"];assert g not in seen;seen.add(g);training.append([i,g,r["name"]])
    known|=seen;dst.write_bytes(("\n".join(sorted(known))+"\n").encode());write(HERE/"training.json",training)
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    initial=len(known);out={}
    for stage,seed in SEEDS.items():
        gen.SEED=seed;rs=list(gen.generate(known));keys={r["geometry"] for r in rs}
        assert len(keys)==100 and keys.isdisjoint(known);known|=keys
        for r in rs:r["name"]=f"local-{seed}-"+r["name"]
        p=HERE/(stage+".jsonl");buf=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rs)
        if p.exists():assert p.read_bytes()==buf
        else:p.write_bytes(buf)
        tiers={t:sum(r["tier"]==t for r in rs) for t in ("H1","H2","H3","H4")};assert set(tiers.values())=={25}
        out[stage]=dict(seed=seed,sha=sha(p),tiers=tiers)
    write(HERE/"banks.json",dict(banks=out,excluded=initial,excluded_sha=sha(dst),training=sha(HERE/"training.json"),source=sha(SOURCE),earlier_sources=sources,generator=sha(__import__("pathlib").Path(gen.__file__))))
    print("isolated",initial,len(known),out,flush=True)
if __name__=="__main__":main()
