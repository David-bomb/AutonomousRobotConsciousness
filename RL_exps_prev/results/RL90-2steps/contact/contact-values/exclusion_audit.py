"""Independent prospective ID-only audit. No grid, feature or outcome from a control enters this audit."""
import json
from hashlib import sha256
from contact_banks import HERE,LAB,OLD,KEY,rows,put
def main():
    files=set(OLD.glob("development-*/block-*.jsonl"))
    origin=LAB/"projects/diplom-rl90-origin"
    files.update((origin/"inverse-history").glob("*-train.jsonl"))
    files.update((origin/"arrival-arbitration").glob("hold-*.jsonl"))
    files.update(OLD.glob("*-hold/block-*.jsonl"));files.update(OLD.glob("transfer-banks-*/block-*.jsonl"))
    for folder in ("diplom-rl90-witness/specific-stations","diplom-rl90-resource/budget-returns","diplom-rl90-late/terminal-options"):
        files.update(p for p in (LAB/"projects"/folder).glob("*.jsonl") if any(x in p.name for x in ("maps","hold-","pick","calib")))
    own={s:{r["geometry"] for r in rows(s)} for s in ("pick","hold-1","hold-2")}
    results={};union=set()
    for p in sorted(files):
        with p.open("rb") as h:ids={m[1].decode() for line in h for m in [KEY.search(line)] if m}
        if not ids:continue
        matches={s:len(ids&x) for s,x in own.items()};assert not any(matches.values()),(p,matches)
        results[p.relative_to(LAB).as_posix()]=dict(count=len(ids),geometry_sha256=sha256("\n".join(sorted(ids)).encode()).hexdigest(),matches=matches)
        union|=ids
    for f in (LAB/"projects/diplom-rl90-resource/excluded-before-budget.txt",OLD/"survey/twin-geometries-2400.txt"):
        ids=set(f.read_text().splitlines());union|=ids
        assert not any(ids&x for x in own.values())
    put(HERE/"exclusion-audit.json",dict(base=18800,synthetic=18576,additional_files=results,union=len(union),
        evaluation={s:dict(n=len(x),overlaps=len(x&union)) for s,x in own.items()}))
    print("geometry IDs only",len(results),len(union),flush=True)
if __name__=="__main__":main()
