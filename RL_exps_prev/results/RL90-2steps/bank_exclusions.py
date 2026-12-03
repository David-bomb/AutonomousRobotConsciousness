"""Check geometry fingerprints across independently registered development banks."""
import argparse
import json

from prepare_wave3 import HERE, digest, encode, put


WORKERS = {
    ("directions","family-fuel"): ("first-maps.jsonl","second-maps.jsonl","pick-maps.jsonl"),
    ("contact","contact-values"): ("hold-1-maps.jsonl","hold-2-maps.jsonl","pick-maps.jsonl"),
    ("geodesics","geodesic-fuel"): ("hold-1.jsonl","hold-2.jsonl","pick.jsonl"),
}


def fingerprints(path):
    if path.suffix==".txt":
        return set(path.read_text(encoding="ascii").splitlines())
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    keys={r["geometry"] for r in rows}
    assert len(keys)==len(rows)
    return keys


def extra():
    ids=set();sources={}
    inventory=HERE/"survey/twin-geometries-2400.txt"
    texts=[("survey/twin-geometries-2400.txt",inventory)]
    for (study,task),names in WORKERS.items():
        local=HERE.parent/("diplom-rl90-"+study)/task
        if not local.is_dir():local=HERE/study/task
        for name in names:
            path=local/name
            if path.exists():texts.append((f"{study}/{task}/{name}",path))
    for name,path in texts:
        keys=fingerprints(path)
        sources[name]=dict(count=len(keys),sha256=digest(path))
        ids.update(keys)
    return ids,sources


def check(family):
    ids,sources=extra()
    folder=HERE/(family+"-hold")
    banks={}
    for path in sorted(folder.glob("block-*.jsonl")):
        keys=fingerprints(path)
        assert len(keys)==100 and not keys.intersection(ids)
        ids.update(keys);banks[path.name]=digest(path)
    assert len(banks)==2
    put(folder/"separation.json",encode(dict(independent_sources=sources,own_banks=banks,
        manifest=digest(folder/"manifest.json"),overlaps=0)))
    print(family,len(banks),"banks checked against",len(sources),"other sources",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family");check(p.parse_args().family)
