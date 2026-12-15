"""Пересчёт точных петель по сохранённым лентам dev у замороженных политик."""
import os
from observation_cycles import inspect
from protocol import HERE, course, digest, read, save

def main():
    layout={r["name"]:course.enriched(r) for r in course.assess_rows("dev")}
    out={}
    folders=sorted((HERE/"baselines").glob("*/summary.json"))+sorted((HERE/"runs").glob("*/*/summary.json"))
    for summary in folders:
        root=summary.parent
        target=root/"dev/observation-cycles.json"
        if not target.exists():
            course.register(target,inspect(root,layout))
        result=read(target)
        assert result["tape"]==digest(root/"dev/rides.json")
        key=root.relative_to(HERE).as_posix()
        out[key]=result["totals"]
    target=HERE/"cycle-overview.json"
    temporary=target.with_suffix(f".{os.getpid()}.tmp")
    save(temporary,dict(n=len(out),by_snapshot=out))
    temporary.replace(target)
    print("verified exact observation recurrence",len(out),flush=True)

if __name__=="__main__":
    main()
