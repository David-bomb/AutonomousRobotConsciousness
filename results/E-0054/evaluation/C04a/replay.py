"""C04a independent full dev replay through the public load_policy callable."""
from collections import Counter
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy
import scipy
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
RESULTS = EXP.parent
ROOT = RESULTS.parent
sys.path[:0] = [str(EXP), str(RESULTS / "E-0018"), str(ROOT)]
from maze.environment import Environment, Status
from maze.levels import Level
from policy54 import BlindView, MOVES, load_policy

DEV = RESULTS / "E-0018/data/dev.jsonl"
C01 = EXP / "runs/C01"
WEIGHTS = C01 / "frozen.pt"
EXPECTED = C01 / "goal.jsonl"
G05 = RESULTS / "E-0021/conditional/runs/G05-u12-dev.jsonl"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(name, value):
    with (HERE/name).open("x", encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((C01/"inputs.json").read_bytes())
    pins = {DEV:manifest["files"][DEV.name], G05:manifest["files"][G05.name],
            WEIGHTS:"b2814e8f3fa82c9abd3e0f068d27fa1769705dbd82c7d588f5dee0a71dc64159",
            EXPECTED:"9eca12575e1bd290bb4324d45a83c6e16a3ceaf17cff680d3da69f2d4574e2d9"}
    pins.update({EXP/k:v for k,v in manifest["code"].items() if k != "run.py"})
    assert all(sha(p)==v for p,v in pins.items())
    public = [f.name for f in fields(BlindView)]
    assert public == ["memory","window","position","dx","dy","fuel_distance","repair_distance","last_move","moved"]
    sources = [ROOT/"maze"/f for f in ("environment.py","grid.py","interface.py","levels.py","memory.py")]
    sources += [RESULTS/"E-0018/policy.py",C01/"selection.json",Path(__file__)]
    save("start.json",dict(utc=datetime.now(timezone.utc).isoformat(),fields=public,threads=1,
         torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__,device="cpu",deterministic=True,
         map_policy="fresh load_policy for each map",sha256={str(p.relative_to(ROOT)):sha(p) for p in [*pins,*sources]}))
    data = rows(DEV)
    old = {r["name"]:r for r in rows(EXPECTED)}
    original = {r["name"]:r for r in rows(G05)}
    assert len(data)==len(old)==len(original)==100 and [r["name"] for r in data]==list(old)
    families,stops = Counter(),Counter()
    errors = []
    commands = length = protected = 0
    with (HERE/"episodes.jsonl").open("x",encoding="utf-8") as f:
        for r in data:
            ref = old[r["name"]]
            controller = load_policy(WEIGHTS)
            level = Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
            scene = Environment(level)
            tape = []
            while scene.status is Status.RUNNING:
                move = controller(BlindView.observe(scene.view))
                tape.append(str(MOVES.index(move)))
                scene.step(move)
            record = dict(name=r["name"],family=r["family"],moves="".join(tape),steps=scene.steps,
                          status=scene.status.name,success=int(scene.status is Status.SUCCESS),
                          repairs=scene.repairs,refuels=scene.refuels)
            different = [k for k,v in record.items() if v != ref[k]]
            if different:
                errors.append([r["name"],different])
            record["different"] = different
            f.write(json.dumps(record)+"\n")
            f.flush()
            commands += scene.steps
            stops[scene.status.name] += 1
            if scene.status is Status.SUCCESS:
                length += scene.steps
                families[r["family"]] += 1
            base = original[r["name"]]
            protected += base["success"] and record["moves"]==base["moves"] and record["status"]==base["status"]
    save("summary.json",dict(maps=len(data),commands=commands,successful_steps=length,families=families,stops=stops,
         preserved_g05_wins=protected,errors=errors,output_sha256=sha(HERE/"episodes.jsonl")))
    if errors:
        raise ValueError(errors)


if __name__=="__main__":
    main()
