"""Проверка фактических разбиений и столбцов учителя без поездок и обновлений."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from verify import BRANCH, DEV, OUT, ROOT, rows, sha, write


def main():
    train=ROOT/"results/E-0020/train-extra/train.jsonl"
    assert sha(train)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
    source=rows(train)
    dev_names={r["name"] for r in rows(DEV)}
    train_names={r["name"] for r in source}
    assert len(train_names)==3000 and len(dev_names)==100 and train_names.isdisjoint(dev_names)
    rng=np.random.default_rng(3601)
    groups={k:[] for k in ("pilot","fit","hold","rl")}
    for family in sorted({r["family"] for r in source}):
        order=rng.permutation(sorted(r["name"] for r in source if r["family"]==family)).tolist()
        for key,part in (("pilot",order[:2]),("hold",order[2:6]),("fit",order[6:24]),("rl",order[24:])):
            groups[key].extend(part)
    stats={}
    inspected={}
    for f,group in (("TB01p","pilot"),("TB01d","fit"),("TB01d","hold")):
        root=BRANCH/"runs"/f
        summary=json.loads((root/"summary.json").read_bytes())
        path=root/(group+".jsonl")
        dataset=root/(group+".npz")
        for p in (path,dataset):
            assert sha(p)==summary["artifacts"][p.name]
            inspected[p.relative_to(BRANCH).as_posix()]=sha(p)
        demos=rows(path)
        assert [r["name"] for r in demos]==groups[group] and all(r["split"]==group for r in demos)
        with np.load(dataset,allow_pickle=False) as pack:
            assert set(pack.files)=={"features","prior","valid","bounded","kind","optimal","descend","counts"}
            assert pack["counts"].tolist()==[len(r["points"]) for r in demos]
            assert pack["kind"].tolist()==[pt["k"] for r in demos for pt in r["points"]]
            n=len(pack["kind"])
            assert pack["features"].shape==(n,8,3,25) and pack["optimal"].shape==(n,8)
            stats[group]=dict(maps=len(demos),samples=n)
    assert stats["pilot"]["samples"]+stats["fit"]["samples"]==json.loads((BRANCH/"runs/TB02/summary.json").read_bytes())["samples"]
    rl=[]
    for f in ("TB03p","TB03t"):
        root=BRANCH/"runs"/f
        path=root/"episodes.jsonl"
        assert sha(path)==json.loads((root/"summary.json").read_bytes())["artifacts"][path.name]
        inspected[path.relative_to(BRANCH).as_posix()]=sha(path)
        rl.extend(r["name"] for r in rows(path))
    assert len(rl)==160 and set(rl)<=set(groups["rl"])
    inputs=json.loads((OUT/"observed-inputs.json").read_bytes())
    assert inputs["teacher_imported"] is False
    assert {k for k in inputs if k.endswith(".jsonl")}=={"results/E-0018/data/dev.jsonl","results/E-0036/runs/TB04/episodes.jsonl"}
    write("teacher-boundary.json",dict(train_sha256=sha(train),teacher_partitions=stats,
          rl_episodes=len(rl),rl_geometries=len(set(rl)),teacher_rl_common_ids=0,teacher_dev_common_ids=0,
          dev_teacher_imported=False,dev_project_data_files=inputs,artifacts_checked=inspected,
          actor_inputs=["memory","window","position","dx","dy","fuel_distance","repair_distance","last_move","moved"],
          teacher_labels=["kind","optimal"],extra_diagnostic_label="descend",source=sha(Path(__file__))))


if __name__=="__main__":
    main()
