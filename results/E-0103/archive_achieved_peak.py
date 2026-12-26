"""Зафиксировать состояние оптимизатора на первой точке с 34 финишами."""
from pathlib import Path
import shutil
import torch

from protocol import HERE, course, digest, read

BRANCH=HERE/"runs/grpo-g4-own-achieved-more-s95002-achieved-elite-transfer"
PARENT=BRANCH/"65536"
OUT=HERE/"achieved-continuation"


def main():
    point=read(PARENT/"summary.json")
    assert point["dev"]==34 and point["commands"]==65550
    snap=OUT/"parent-state.pt"
    OUT.mkdir(exist_ok=True)
    if not snap.exists():
        tmp=snap.with_suffix(".tmp")
        shutil.copyfile(BRANCH/"state.pt",tmp)
        ck=torch.load(tmp,map_location="cpu",weights_only=False)
        frozen=torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)
        assert all(torch.equal(v,ck["net"][k]) for k,v in frozen["state"].items())
        assert (ck["commands"],ck["updates"],ck["groups"])==(point["commands"],point["updates"],point["groups"])
        assert ck["adam"]["state"] and len(ck["cuda"])>0
        tmp.replace(snap)
    ck=torch.load(snap,map_location="cpu",weights_only=False)
    tape=OUT/"parent-groups.jsonl"
    if not tape.exists():
        with (BRANCH/"groups.jsonl").open("rb") as file:
            prefix=file.read(ck["tape"])
        assert len(prefix)==ck["tape"] and len(prefix.splitlines())==point["groups"]
        tmp=tape.with_suffix(".tmp")
        tmp.write_bytes(prefix)
        tmp.replace(tape)
    course.register(OUT/"parent-registration.json",dict(code=digest(Path(__file__)),parent=digest(PARENT/"summary.json"),
                    weights=digest(PARENT/"weights.pt"),checkpoint=digest(snap),prefix=digest(tape),commands=ck["commands"],
                    updates=ck["updates"],groups=ck["groups"],tape_length=ck["tape"]))
    print("Archived exact branch point",ck["commands"],ck["updates"],ck["groups"],flush=True)


if __name__=="__main__":
    main()
