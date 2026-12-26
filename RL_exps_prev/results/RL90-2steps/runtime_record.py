"""Supplement the first-wave seal with an import inventory and source snapshot from a train-only smoke run."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path("C:/Users/David/University/Diplom").resolve()
LAB=Path(__file__).resolve().parent
WAVE=ROOT/"results/RL90-2steps/wave1"
def main():
    sys.path[:0]=[str(WAVE),str(ROOT)]
    native=set()
    def observe(event,args):
        if event=="ctypes.dlopen" and args and isinstance(args[0],str):
            p=Path(args[0]).resolve()
            if p.is_file() and p.is_relative_to(ROOT):native.add(p)
    sys.addaudithook(observe)
    from maze.environment import Environment,Status
    from maze.levels import Level
    from maze.interface import Move
    from rl90_wave1 import load
    import torch
    torch.set_num_threads(1)
    record=json.loads((ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines()[0])
    env=Environment(Level.parse("\n".join([record["name"],f'{record["fuel"]} {record["health"]}',*record["grid"]])),health_period=2)
    ctrl=load((WAVE/"selection.json").read_bytes())
    while env.status==Status.RUNNING:env.step(tuple(Move)[int(ctrl.scores(env.view).argmax())])
    sources={Path(mod.__file__).resolve() for mod in sys.modules.values() if getattr(mod,"__file__",None)}
    sources={p for p in sources if p.is_file() and p.suffix==".py" and p.is_relative_to(ROOT)
             and not p.is_relative_to(ROOT/"venv")}
    registered=json.loads((WAVE/"seal.json").read_bytes())["files"]
    saved={str((WAVE/f).resolve()):h for f,h in registered.items()}
    output={};archive=LAB/"wave1-runtime.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        allpaths=sources|native|{Path(p) for p in saved if p.endswith(".py")}
        for p in sorted(allpaths):
            data=p.read_bytes();digest=sha256(data).hexdigest();key=p.relative_to(ROOT).as_posix()
            if str(p) in saved:assert saved[str(p)]==digest,key
            output[key]=dict(sha256=digest,in_seal=str(p) in saved)
            if not p.is_relative_to(WAVE):z.writestr(key,data)
    record=dict(smoke_train_geometry=record["geometry"],outcome=env.status.name,steps=env.steps,files=output,
                archive_sha256=sha256(archive.read_bytes()).hexdigest())
    (LAB/"wave1-runtime.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(len(output),env.status.name,env.steps,record["archive_sha256"])
if __name__=="__main__":main()
