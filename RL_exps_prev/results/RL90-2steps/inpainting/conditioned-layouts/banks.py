from common import HERE,LAB,RUN,FRESH,write,sha
import importlib
import json
from pathlib import Path

def main():
    director=LAB/"projects/diplom-rl90";root=LAB/"projects";resource=root/"diplom-rl90-time-reserve/delay-values"
    earlier=RUN/"messages/gauge-message";files=[earlier/"excluded-geometry.txt",resource/"excluded.txt"]
    groups={"delay":resource,"extended-fuel":root/"diplom-rl90-directions/family-mandatory-test",
            "messages":earlier,"second-contact":root/"diplom-rl90-service-sequence/second-contact"}
    published=json.loads((director/"parallel-bank-audit.json").read_bytes())
    for key,(n,h) in published["sources"].items():
        kind,suffix=key.split("/",1);p=groups[kind]/suffix
        assert sha(p)==h;files.append(p)
    for name in ("origin-policy","mixed-budget","capacity-policy"):
        files.extend(director/(name+"-hold")/("block-"+str(i)+".jsonl") for i in (1,2))
    keys=set();sources=[]
    for p in files:
        with p.open(encoding="utf8") as f:added={s.strip() for s in f} if p.suffix==".txt" else {json.loads(s)["geometry"] for s in f}
        sources.append([str(p),sha(p),len(added),len(added-keys)]);keys.update(added)
    fp=HERE/"excluded.txt";fp.write_bytes(("\n".join(sorted(keys))+"\n").encode())
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps");prior=set(keys);banks={}
    for stage,seed in (("pick",891137703),("hold-1",891137701),("hold-2",891137702)):
        gen.SEED=seed;rows=list(gen.generate(prior));g={r["geometry"] for r in rows};assert len(g)==100 and g.isdisjoint(prior)
        prior.update(g)
        for r in rows:r["name"]="inpaint-"+str(seed)+"-"+r["name"]
        p=HERE/(stage+".jsonl");data=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows)
        if p.exists():assert p.read_bytes()==data
        else:p.write_bytes(data)
        banks[stage]=dict(seed=seed,sha=sha(p),tiers={t:sum(r["tier"]==t for r in rows) for t in ("H1","H2","H3","H4")})
    write(HERE/"banks.json",dict(excluded=len(keys),excluded_sha=sha(fp),sources=sources,banks=banks,generator=sha(Path(gen.__file__))))
    print("banks",len(keys),banks,flush=True)
if __name__=="__main__":main()
