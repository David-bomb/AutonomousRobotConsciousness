from collections import defaultdict, Counter
from pathlib import Path
from protocol import HERE, course, digest, read
import json

OUT=HERE/"exposure39"

def summarize(folder,labels):
    receipt=read(folder/"summary.json")
    with (folder.parent/"groups.jsonl").open(encoding="utf-8") as f:
        groups=[json.loads(next(f)) for _ in range(receipt["groups"])]
    assert groups[-1]["commands"]==receipt["commands"] and groups[-1]["updates"]==receipt["updates"]
    assert all(len(q["rides"])==4 for q in groups)
    rows=defaultdict(Counter)
    shapes=set()
    ids=set()
    for q in groups:
        tid=q["task"]
        band,geometry=labels.get(tid,("skill_train",None))
        if geometry is not None:
            shapes.add(geometry)
            ids.add(tid)
        for key in (band,"all"):
            rows[key].update(groups=1,trips=4,finishes=q["wins"],different=q["varying"],mixed=0<q["wins"]<4,
                commands=sum(t["steps"] for t in q["rides"]),returns=sum(t["actual_return"] for t in q["rides"]))
    assert rows["all"]["commands"]==receipt["commands"]
    return dict(path=folder.relative_to(HERE).as_posix(),summary=digest(folder/"summary.json"),
                family_geometries=len(shapes),family_tasks=len(ids),
                native_geometries=sum(labels[k][0]=="native" for k in ids),by_band=dict(rows),
                dev=receipt["dev"],skills=receipt["skills"],dev_status=receipt["dev_status"])


def main():
    frontier=HERE/"family-frontier/train.json"
    old=HERE/"greedy-retry/candidates.json"
    labels={x["task_id"]:(k,x["geometry"]) for k,v in read(frontier).items() for x in v}
    sample=read(old)["labels"]
    bands=Counter(labels[k][0] for k in sample)
    assert len(labels)==5686 and len(sample)==720 and len(bands)==6 and set(bands.values())=={120}
    runs={}
    for name in ("side-choice-prior-2048","route39-gap-close-128","retention39-g1-direct","prior38-continued-8192"):
        root=HERE/"runs"/f"grpo-g4-{name}-s95002-elite-transfer"
        steps=sorted(int(p.parent.name) for p in root.glob("*/summary.json"))
        runs[name]=[summarize(root/str(n),labels) for n in steps]
        tail=runs[name][-1]
        print(name,tail["family_geometries"],tail["native_geometries"],tail["by_band"]["all"],tail["skills"],flush=True)
    full=set(labels[k][1] for k in labels)
    subset=set(labels[k][1] for k in sample)
    course.register(OUT/"result.json",dict(code=digest(Path(__file__)),bank=digest(frontier),selected=digest(old),
          bank_tasks=len(labels),bank_geometry=len(full),selected_tasks=len(sample),selected_geometry=len(subset),
          selected_by_band=bands,shots=runs))

if __name__=="__main__":main()
