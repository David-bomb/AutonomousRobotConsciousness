"""Сверка первого решения с архивом dev без запуска эпизодов и шагов среды."""
import json
from freeze import DEV, EXP, OUT, obj, sha, save_once, require
from errors import level, SEAL
import one_pass as run
from maze.grid import cell, wave, locations
from maze.memory import CellMemory
from pathlib import Path


def initial(row):
    lv = level(row)
    x,y = lv.start
    grid = lv.grid
    services = {p:c for c in "FR" for p in locations(grid,c)}
    state = CellMemory(len(grid[0]),len(grid),services)
    window = tuple("".join(cell(grid,i,j) for i in range(x-1,x+2)) for j in range(y-1,y+2))
    def distance(k):
        return next((d for p,d,_ in wave(grid,locations(grid,k)) if p==lv.start), None)
    return run.BlindView(state.update(lv.start,window),window,lv.start,lv.goal[0]-x,lv.goal[1]-y,
                         distance("F"),distance("R"),None,None)


def check():
    spec,models = run.prepare()
    require(sha(DEV)==spec["dev"],"dev")
    views = {v["name"]:initial(v) for v in (json.loads(row) for row in DEV.read_bytes().splitlines() if row.strip())}
    require(len(views)==100,"initial observations")
    matched = {}
    with run.torch.inference_mode():
        for z in spec["checkpoints"]:
            path = EXP/z["point"]/"dev/rides.json"
            require(sha(path)==z["tape"],"tape")
            saved = {t["name"]:int(t["commands"][0]) for t in obj(path)}
            predicted = {name:run.decide(models[z["id"]],view) for name, view in views.items()}
            require(saved==predicted,z["id"])
            matched[z["id"]]=len(saved)
    save_once(OUT/"first-commands.json",dict(selection=SEAL, dev=spec["dev"], runner=sha(Path(run.__file__)),
              checker=sha(Path(__file__)), initial_decisions_equal=matched, environment_steps=0))
    print("First commands on archived dev observations",matched)


if __name__=="__main__":
    check()
