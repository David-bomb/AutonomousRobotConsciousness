import importlib,json
from pathlib import Path
from pair_common import HERE,LAB,ANCESTOR,read,write,sha
def main():
    director=LAB/"projects/diplom-rl90";root=LAB/"projects";files=[ANCESTOR/"excluded.txt"]
    roots={"belief-rollout/closed-loop-worlds":root/"diplom-rl90-belief-rollout/closed-loop-worlds",
           "curriculum/hard-terminal":root/"diplom-rl90-curriculum/hard-terminal","inpainting/conditioned-layouts":root/"diplom-rl90-inpainting/conditioned-layouts",
           "policy-history/replay-origins":ANCESTOR}
    audit=read(director/"late-map-separation.json")
    for key,rec in audit["blocks"].items():
        prefix,name=key.rsplit("/",1);p=roots.get(prefix,director/prefix)/name;assert sha(p)==rec["sha256"];files.append(p)
    files.extend(director/"pocket-policy-hold"/("block-"+str(j)+".jsonl") for j in (1,2))
    known=set();sources=[]
    for p in dict.fromkeys(files):
        keys={s.strip() for s in p.read_text().splitlines()} if p.suffix==".txt" else {json.loads(s)["geometry"] for s in p.read_bytes().splitlines()}
        assert all(len(g)==64 for g in keys);sources.append([str(p),sha(p),len(keys),len(keys-known)]);known|=keys
    dst=HERE/"excluded.txt";dst.write_bytes(("\n".join(sorted(known))+"\n").encode());earlier=len(known)
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps");banks={}
    for stage,seed in (("hold-1",893348101),("hold-2",893348102),("causal",893348103)):
        gen.SEED=seed;rows=list(gen.generate(known));keys={r["geometry"] for r in rows};assert len(keys)==100 and keys.isdisjoint(known);known.update(keys)
        for r in rows:r["name"]=f"paired-{seed}-"+r["name"]
        p=HERE/(stage+".jsonl");data=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows)
        if p.exists():assert p.read_bytes()==data
        else:p.write_bytes(data)
        banks[stage]=dict(seed=seed,sha=sha(p),tiers={t:sum(r["tier"]==t for r in rows) for t in ("H1","H2","H3","H4")})
    write(HERE/"banks.json",dict(excluded=earlier,excluded_sha=sha(dst),sources=sources,banks=banks,
                                central=sha(director/"late-map-separation.json"),generator=sha(Path(gen.__file__))))
    print("cold banks",earlier,banks,flush=True)
if __name__=="__main__":main()
