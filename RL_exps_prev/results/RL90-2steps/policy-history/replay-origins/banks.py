from pathlib import Path
import json
from common import HERE,LAB,RUN,SHARED,read,write,sha,importlib

def main():
    director=LAB/"projects/diplom-rl90";prior=RUN/"inpainting/conditioned-layouts"
    files=[prior/"excluded.txt",SHARED/"excluded-before-cold.txt",*(SHARED/(s+"-geometry.txt") for s in ("first","second","pick"))]
    files.extend(prior/(s+".jsonl") for s in ("pick","hold-1","hold-2"))
    for name in ("capacity-causal","observable-lookahead","early-probe"):
        files.extend(director/(name+"-hold")/(f"block-{i}.jsonl") for i in (1,2))
    roots={"causal":director/"capacity-causal-hold","curriculum":LAB/"projects/diplom-rl90-curriculum/hard-terminal","inpainting":prior}
    for key,rec in read(director/"concurrent-map-separation.json")["files"].items():
        kind,name=key.split("/",1);p=roots[kind]/name;assert sha(p)==rec["sha256"];files.append(p)
    previous=read(prior/"banks.json")
    assert all(Path(p).is_file() and sha(Path(p))==h for p,h,_,_ in previous["sources"])
    known=set();manifest=[]
    for p in dict.fromkeys(files):
        vals=({x.strip() for x in p.read_text().splitlines()} if p.suffix==".txt" else {json.loads(s)["geometry"] for s in p.read_bytes().splitlines()})
        assert all(len(g)==64 for g in vals);manifest.append([str(p),sha(p),len(vals),len(vals-known)]);known.update(vals)
    p=HERE/"excluded.txt";p.write_bytes(("\n".join(sorted(known))+"\n").encode());prior_count=len(known)
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps");banks={}
    for stage,seed in (("pick",893347103),("hold-1",893347101),("hold-2",893347102)):
        gen.SEED=seed;rows=list(gen.generate(known));keys={r["geometry"] for r in rows};assert len(keys)==100 and keys.isdisjoint(known)
        known.update(keys)
        for r in rows:r["name"]=f"replay-{seed}-"+r["name"]
        path=HERE/(stage+".jsonl");data=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows)
        if path.exists():assert path.read_bytes()==data
        else:path.write_bytes(data)
        banks[stage]=dict(seed=seed,sha=sha(path),tiers={s:sum(r["tier"]==s for r in rows) for s in ("H1","H2","H3","H4")})
    write(HERE/"banks.json",dict(excluded=prior_count,excluded_sha=sha(p),sources=manifest,banks=banks,generator=sha(Path(gen.__file__)),
             registered_other_seeds=[291139801,291139802],prior_director_manifests={name:sha(director/name) for name in ("concurrent-map-separation.json","parallel-bank-audit.json")}))
    print("fresh banks",prior_count,banks,flush=True)
if __name__=="__main__":main()
