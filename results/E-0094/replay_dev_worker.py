"""Сравнивает записанные команды dev на GPU с выводом замороженного CPU-пакета."""
import json
import os
import subprocess
import sys

from episodes import MOVES, Ride, digest, load_rows, write_json
from series import EVAL, RUNS, finish, read, register


def main():
    model = "C94-200-Q"
    run = "C94-DEV-WORKER-200"
    selected = read(RUNS/model/"result.json")["selected"]
    recorded = RUNS/model/(selected+"-dev.jsonl")
    package = EVAL/"frozen/c94-200"
    weights = package/"bundle/frozen.pt"
    registration = read(package/"registered.json")["spec"]
    assert digest(weights) == digest(RUNS/model/(selected+".pt")) == registration["files"]["frozen.pt"]
    assert digest(package/"bundle/policy_impl.py") == registration["files"]["policy_impl.py"]
    register(run,"Совпадают ли команды замороженного CPU-пакета с записанным GPU-выводом?",
             "Q/200, выбранный снимок, все сохранённые поездки dev-100",
             parent=model, expected="Все команды совпадают", split="dev", snapshot=selected,
             dev_records_sha256=digest(recorded), weights=digest(weights),
             method="Реконструкция публичных снимков по сохранённым командам; расхождения по карте и ходу")
    out = RUNS/run
    out.mkdir(exist_ok=True)
    if (out/"result.json").exists():
        return
    dev = {row["name"]:row for row in load_rows("dev")}
    trajectories = [json.loads(line) for line in recorded.read_bytes().splitlines()]
    assert len(trajectories) == len(dev) == 100
    assert {row["name"] for row in trajectories} == dev.keys()
    inputs = []
    expected = []
    for row in trajectories:
        ride = Ride(dev[row["name"]], row["reward"])
        for step, code in enumerate(row["commands"],1):
            view = ride.view()
            fields = (view.memory,view.window,view.position,view.dx,view.dy,view.fuel_distance,
                      view.repair_distance,view.last_move.name if view.last_move else None,view.moved)
            inputs.append(json.dumps(fields))
            expected.append((row["name"],step,MOVES[int(code)].name))
            ride.step(int(code))
        assert ride.record()["status"] == row["status"]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", PYTHONIOENCODING="utf-8")
    worker = subprocess.run([sys.executable,"-I","-B",str(package/"runtime/worker.py"),weights.name,"{}"],
                            cwd=package/"bundle",env=environment,input="\n".join(inputs)+"\n",
                            encoding="utf-8",capture_output=True,check=True)
    actual = worker.stdout.splitlines()
    assert len(actual) == len(expected)
    differences = [dict(map=name,step=step,gpu=gpu,cpu=cpu)
                   for (name,step,gpu),cpu in zip(expected,actual) if gpu!=cpu]
    write_json(out/"result.json",dict(candidate=model,selected=selected,dev_maps=len(trajectories),
               commands=len(actual),unique_public_inputs=len(set(inputs)),mismatches=differences,
               weights_sha256=digest(weights),recorded_sha256=digest(recorded),
               worker_sha256=digest(package/"runtime/worker.py")))
    status=f"{len(actual)} команд dev, расхождений {len(differences)}"
    finish(run,status,f"../../results/E-0094/runs/{run}/result.json")
    print(status)


if __name__=="__main__":
    main()
