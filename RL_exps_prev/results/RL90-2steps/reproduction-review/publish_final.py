"""Copy measured results and experiment scripts into the named Diplom experiment directory."""
import os
from pathlib import Path
import re
import shutil
from model_bundle import digest
from paired_results import read

LAB=Path(__file__).resolve().parent
DIP=Path("C:/Users/David/University/Diplom")
TARGET=DIP/"results/RL90-2steps/reproduction-review"
OLD_README_SHA="1a75910791da10b51c1274709bc90e068b26df3ca080c7bbe0d730cc3a2e3091"


def copy_once(name):
    source=LAB/name;dest=TARGET/name
    dest.resolve().relative_to(TARGET.resolve())
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        if name in ("w4/backup/original-w4.zip","w6/rollback.zip","w9/rollback.zip","w36/rollback.zip"):
            os.link(source,dest)
        else:
            shutil.copyfile(source,dest)
    if digest(source)!=digest(dest):raise ValueError(f"Different file in Diplom: {dest}")


def write_owned(path,payload,previous):
    if path.exists() and path.read_bytes()!=payload and digest(path) not in previous:
        raise ValueError(f"Changed independently in Diplom: {path}")
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists() or path.read_bytes()!=payload:path.write_bytes(payload)


def publish():
    config=read(LAB/"publication.json")
    for name in config["files"]:copy_once(name)
    for name in ("path-heads","w4","w6","w9","w36","w9/guard"):
        for script in sorted((LAB/name).glob("*.py")):
            copy_once(script.relative_to(LAB))
    for wave,spec in read(LAB/"final-inputs.json").items():
        for name in ("episodes.json","conditions.json","summary.json"):
            copy_once(Path(spec["control"])/name)
    for name in config["additional_controls"]:
        for filename in ("episodes.json","conditions.json","summary.json"):
            copy_once(Path(name)/filename)
    # Link the secondary lab notes to local published files when available.
    # Costly intermediate journals remain in the canonical Lab working directory.
    for name in config["notes"]:
        src=LAB/name;dest=TARGET/name
        def resolve(match):
            url=match.group(1)
            if url.startswith(("#","https://")):return match.group(0)
            name,marker,anchor=url.partition("#")
            target=(src.parent/name).resolve()
            planned={(TARGET/n).resolve() for n in config["notes"]}
            if (dest.parent/name).exists() or (dest.parent/name).resolve() in planned:return match.group(0)
            if not target.exists():raise FileNotFoundError(target)
            return "]("+Path(os.path.relpath(target,dest.parent)).as_posix()+marker+anchor+")"
        rendered=re.sub(r"\]\(([^)]+)\)",resolve,src.read_text(encoding="utf8"))
        previous={digest(src)}
        if name=="README.md":previous.add(OLD_README_SHA)
        write_owned(dest,rendered.encode(),previous)


if __name__=="__main__":publish()
