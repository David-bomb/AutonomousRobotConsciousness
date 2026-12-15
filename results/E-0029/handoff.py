"""Сформировать манифест замороженного вывода без запуска среды."""
import argparse
import hashlib
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=HERE/"runs"


def describe(path):
    return {"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("O02","O06","O10"))
    stage=parser.parse_args().stage
    assert (DATA/(stage+"-complete.json")).exists()
    cfg=json.loads((DATA/(stage+"-selected.json")).read_text(encoding="utf-8"))
    where={"O02":HERE,"O06":HERE/"outcome","O10":HERE/"start"}[stage]
    weight=DATA/{"O02":"frozen.pt","O06":"outcome-frozen.pt","O10":"start-frozen.pt"}[stage]
    assert describe(weight)["sha256"]==cfg["sha256"]
    dependencies=[where/n for n in ("direction_base.py","route_base.py")]
    if stage in ("O06","O10"):
        dependencies.append(where/"joint_base.py")
    if stage=="O10":
        dependencies.extend([where/"outcome_base.py",where/"guard_base.py"])
    dependencies += [ROOT/"results/E-0018/policy.py",
                     *[ROOT/"maze"/n for n in ("environment.py","grid.py","interface.py","levels.py","memory.py")]]
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert describe(dev)["sha256"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    result=dict(stage=stage,selected=cfg,module=describe(where/"policy_impl.py"),weights=describe(weight),
                dependencies=list(map(describe,dependencies)), data=describe(dev),
                trace=describe(DATA/(cfg["tag"]+"-dev.jsonl")), score=describe(DATA/(cfg["tag"]+"-score.json")),
                import_roots=list(map(str,(where,ROOT/"results/E-0018",ROOT))),
                entry="policy_impl.load_policy(weights_path)(BlindView.observe(env.view))",
                inference="CPU float32; torch.set_num_threads(1); per-map fresh Environment and policy; deterministic argmax.",
                move_order="enumeration order of maze.interface.Move",
                paths_scope="E-0018 dev/100 only")
    path=DATA/(stage+"-handoff.json")
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(cfg)


if __name__=="__main__":
    main()
