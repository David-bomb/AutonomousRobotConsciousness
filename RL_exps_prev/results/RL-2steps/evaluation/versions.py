"""Record local source modules and native policy libraries in actual loader imports."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import argparse
import json
import platform
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/"results/diplom-rl80"),str(ROOT/"results/verification-rl80")]
dlls=set()
def imported(event,args):
    if event=="ctypes.dlopen" and args and args[0]:
        path=Path(args[0])
        if path.is_absolute() and path.is_relative_to(ROOT) and path.is_file():
            dlls.add(path.resolve())
sys.addaudithook(imported)
from evaluate import MODELS, RESULTS, persist
from maze.environment import Environment
from maze.levels import Level
import torch
import numpy

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("condition")
    a=ap.parse_args()
    folder=HERE/a.condition
    lock=json.loads((folder/"lock.json").read_bytes())
    arm=lock["arm"]
    path=HERE.parent/arm/"model.pt" if lock["trained"] else RESULTS/MODELS[arm][1]
    apath=path.read_bytes()
    assert sha256(apath).hexdigest()==lock["weights"]
    sys.path.insert(0,str(path.parent))
    model=import_module(lock["module"]).load(apath)
    env=Environment(Level.parse("Synthetic\n16 16\n#########\n#A.....B#\n#F.R.F.R#\n#########"),health_period=lock["period"])
    move=model.choose(env.view)
    sources=set(dlls)
    for module in list(sys.modules.values()):
        name=getattr(module,"__file__",None)
        if name:
            f=Path(name).resolve()
            if f.is_relative_to(ROOT) and not f.is_relative_to(ROOT/"venv") and f.suffix in (".py",".dll"):
                sources.add(f)
    # The worker interpreter imports __main__ through multiprocessing; the measurement orchestration
    # files remain listed separately from the runtime policy and physical modules.
    checks={f.relative_to(ROOT).as_posix():sha256(f.read_bytes()).hexdigest() for f in sorted(sources)}
    result=dict(arm=arm,weights=lock["weights"],module=lock["module"],python=platform.python_version(),
                numpy=numpy.__version__,torch=torch.__version__,synthetic_first_move=move.name,sources=checks)
    persist(folder/"deployment.json",result)
    print(a.condition,len(checks),len(dlls),move.name)

if __name__=="__main__":main()
