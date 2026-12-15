from collections import Counter
import json
import numpy as np
from common89 import append, output, save, sha
from fit89 import indexes


def report(rows):
    results={}
    for arm in ("W","L"):
        sample=[r[arm] for r in rows]
        stops=Counter(s["status"] for s in sample)
        sources=sum((Counter(s["origins"]) for s in sample),Counter())
        results[arm]=dict(stops=stops,decisions=sources,steps=sum(s["steps"] for s in sample),
                          unique_quantiles=np.quantile([s["unique"] for s in sample],[0,.25,.5,.75,1]).tolist(),
                          median_distinct_frames=float(np.median([s["distinct"] for s in sample])),
                          queries=sum(s["queries"] for s in sample))
    return dict(maps=len(rows),arms=results,shared_initial=sum(r["shared_initial"] for r in rows),
                shared_frames=sum(r["shared_frames"] for r in rows),
                different_tapes=sum(r["different_tapes"] for r in rows))


if __name__=="__main__":
    out=output("LR01-SUM")
    all_maps=[]
    for folder,item in indexes():
        file=folder/item["trace"]
        if sha(file)!=item["trace_sha"]:
            raise ValueError("raw observations changed")
        trace=json.loads(file.read_bytes())
        entry=dict(name=trace["name"],family=trace["family"],role=trace["role"],trace_sha=item["trace_sha"])
        views={}
        for arm in ("W","L"):
            record=trace[arm]
            e=record["episode"]
            frames=record["frames"]
            views[arm]=[json.dumps(f["view"],sort_keys=True,separators=(",",":")) for f in frames]
            entry[arm]=dict(status=e["status"],steps=e["steps"],unique=e["unique"],origins=Counter(e["origins"]),
                            distinct=len(set(views[arm])),queries=record["reasons"].get("reachable",0))
        entry["shared_initial"]=views["W"][0]==views["L"][0]
        assert entry["shared_initial"]
        entry["shared_frames"]=len(set(views["W"])&set(views["L"]))
        entry["different_tapes"]=trace["W"]["episode"]["moves"]!=trace["L"]["episode"]["moves"]
        append(out/"maps.jsonl",entry)
        all_maps.append(entry)
    save(out/"result.json",dict(all=report(all_maps),
                               roles={k:report([r for r in all_maps if r["role"]==k])
                                      for k in ("fit","tune","held")},
                               families={k:report([r for r in all_maps if r["family"]==k])
                                         for k in sorted({r["family"] for r in all_maps})}))
