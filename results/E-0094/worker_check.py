"""Проверка изолированного процесса штатного оценщика на трёх учебных картах."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from episodes import HERE, MOVES, Ride, digest, load_rows, write_json
from series import EVAL, RUNS, register, finish


def main():
    run = "C94-WORKER"
    register(run,"Изолированный CPU-вывод на тех же BlindView","Три train, замороженный C94-SPEED",
             scope="train only",expected="commands match independent CPU inference",seed=9403)
    out = RUNS/run
    out.mkdir(exist_ok=False)
    frozen = EVAL/"frozen/e41-rl10/runtime"
    with tempfile.TemporaryDirectory(dir=out) as directory:
        folder = Path(directory)
        shutil.copytree(frozen,folder/"runtime")
        bundle=folder/"bundle"
        bundle.mkdir()
        shutil.copyfile(HERE/"policy_impl.py",bundle/"policy_impl.py")
        weights=RUNS/"C94-SPEED/step-4096.pt"
        shutil.copyfile(weights,bundle/"model.pt")
        import torch
        from policy_impl import load_policy
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.inference_mode():
            policy=load_policy(weights)
            payload=[]
            expected=[]
            for row in load_rows("train")[:3]:
                ride=Ride(row,"base")
                while True:
                    v=ride.view()
                    payload.append(json.dumps([v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,
                                              v.repair_distance,v.last_move.name if v.last_move else None,v.moved]))
                    action=policy(v)
                    expected.append(action.name)
                    if ride.step(MOVES.index(action))[1]:
                        break
        process=subprocess.run([sys.executable,"-I","-B",str(folder/"runtime/worker.py"),"model.pt","{}"],
                               input="\n".join(payload)+"\n",text=True,capture_output=True)
        (out/"stderr.txt").write_text(process.stderr,encoding="utf-8")
        process.check_returncode()
        assert process.stdout.splitlines()==expected
    write_json(out/"result.json",dict(train_maps=3,matching_commands=len(expected),weights=digest(weights),
                                     source=digest(HERE/"policy_impl.py")))
    finish(run,f"Совпали все {len(expected)} команд",f"../../results/E-0094/runs/{run}/result.json")
    print(run,len(expected))


if __name__=="__main__":
    main()

