from common import HERE,DIP,RUN,write,sha
import importlib
import json
import os
from pathlib import Path

def register():
    projects = next((p for p in HERE.parents if p.name=="projects" and (p/"diplom-rl90").is_dir()),
                    Path(os.environ.get("CODEX_LAB_ROOT","C:/Users/David/pers_projects/Codex_research_lab"))/"projects")
    old = RUN / "geodesics/geodesic-fuel"
    files = [old / "excluded-geometry.txt"] + [old / (s+".jsonl") for s in ("hold-1","hold-2","pick")]
    directory=projects/"diplom-rl90"
    files.extend(sorted(directory.glob("*-hold/block-*.jsonl")))
    files.extend(sorted(directory.glob("transfer-banks-*/block-*.jsonl")))
    files.extend(sorted((projects/"diplom-rl90-directions/family-mandatory-test").glob("*.jsonl")))
    files.append(directory/"survey/twin-geometries-2400.txt")
    for name,work,paths in (("directions","family-fuel",("first-maps","second-maps","pick-maps")),("contact","contact-values",("hold-1-maps","hold-2-maps","pick-maps"))):
        files.extend(projects/("diplom-rl90-"+name)/work/(p+".jsonl") for p in paths)
    geom=set(); sources=[]
    for p in files:
        with p.open(encoding="utf8") as f:
            keys={line.strip() for line in f} if p.suffix==".txt" else {json.loads(line)["geometry"] for line in f}
        assert all(len(k)==64 and set(k)<=set("0123456789abcdef") for k in keys)
        sources.append([str(p),sha(p),len(keys),len(keys-geom)])
        geom.update(keys)
    path=HERE/"excluded-geometry.txt";path.write_bytes(("\n".join(sorted(geom))+"\n").encode())
    gen=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    used=set(geom); banks={}
    for stage,seed in (("pick",891136603),("hold-1",891136601),("hold-2",891136602)):
        gen.SEED=seed;rows=list(gen.generate(used));keys={r["geometry"] for r in rows}
        assert len(keys)==100 and keys.isdisjoint(used);used.update(keys)
        for row in rows:
            row["name"]="gauge-"+str(seed)+"-"+row["name"]
        out=HERE/(stage+".jsonl")
        data=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows)
        if out.exists(): assert out.read_bytes()==data
        else:out.write_bytes(data)
        banks[stage]=dict(sha=sha(out),seed=seed,count=len(keys))
        print(stage,banks[stage],flush=True)
    write(HERE/"banks.json",dict(excluded=len(geom),sha=sha(path),sources=sources,banks=banks,generator=sha(Path(gen.__file__))))
if __name__=="__main__":register()
