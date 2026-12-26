"""Freeze the paths used by the independent public-API dev replay."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=HERE/"runs"


def describe(p):
    return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    assert (DATA/"PH04-complete.json").is_file()
    pick=json.loads((DATA/"PH-RL-selected.json").read_bytes())
    weight=DATA/"frozen.pt"
    assert describe(weight)["sha256"]==pick["sha256"]
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert describe(dev)["sha256"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    dependencies=[HERE/n for n in ("guard_base.py","direction_base.py","route_base.py","path_kernel.dll","path_kernel.cpp")]
    dependencies+=[ROOT/"results/E-0018/policy.py",*[ROOT/"maze"/n for n in ("environment.py","grid.py","interface.py","levels.py","memory.py")]]
    manifest=dict(phase="PH06",selected=pick,module=describe(HERE/"policy_impl.py"),weights=describe(weight),
          dependencies=list(map(describe,dependencies)),input=describe(dev),
          reference=describe(DATA/(pick["tag"]+"-dev.jsonl")),score=describe(DATA/(pick["tag"]+"-score.json")),
          import_roots=list(map(str,(HERE,ROOT/"results/E-0018",ROOT))),threads=1,device="cpu",seed=0,
          entry="policy_impl.load_policy(weights_path)(BlindView.observe(env.view))",
          inference="fresh native env and actor per map, deterministic, one ride on each of 100 E18-dev maps; compare commands, steps, status, repairs, refuels")
    target=DATA/"PH06-handoff.json"
    if target.exists():
        assert json.loads(target.read_bytes())==manifest
    else:
        target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(pick)


if __name__=="__main__":
    main()
