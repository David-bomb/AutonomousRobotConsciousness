"""Семейства поворотов для тех же 720 учебных стартов с проверкой выполнимости."""
from collections import Counter
from pathlib import Path
from frontier_data import FOLDER
from protocol import HERE, course, digest, identity, read
from rotation_probe import transformed
from audit_splits import shape

OUT=HERE/"direction-course"

def main():
    labels=read(HERE/"greedy-retry/candidates.json")["labels"]
    source=read(FOLDER/"train.json")
    parents={r["task_id"]:r for rows in source.values() for r in rows if r["task_id"] in labels}
    assert len(parents)==720
    index={}
    bank={}
    for task,row in parents.items():
        ids=[]
        for mirror in (False,True):
            for turns in range(4):
                v=transformed(row,turns,mirror)
                k=identity(v)
                assert v["geometry"]==shape(v["grid"]) and "train" in v["name"]
                assert (v["fuel"],v["health"])==(row["fuel"],row["health"])
                assert max(len(v["grid"]),len(v["grid"][0]))<=64
                assert course.CourseRide(v).shortest==row["feasible_length"]
                # Preserve the native label when one orientation is the parent itself.
                if k==task:
                    v=row
                bank.setdefault(k,dict(v,task_id=k))
                ids.append(k)
        assert ids[0]==task and len(ids)==8
        index[task]=ids
    course.register(OUT/"train.json",{"rotations":list(bank.values())})
    course.register(OUT/"index.json",index)
    course.register(OUT/"check.json",dict(source=digest(FOLDER/"train.json"),eligible=digest(HERE/"greedy-retry/candidates.json"),
           script=digest(Path(__file__)),train=digest(OUT/"train.json"),index=digest(OUT/"index.json"),
           parents=len(index),distinct_tasks=len(bank),distinct_orientations=Counter(len(set(v)) for v in index.values())))
    print(len(index),len(bank),flush=True)

if __name__=="__main__":
    main()
