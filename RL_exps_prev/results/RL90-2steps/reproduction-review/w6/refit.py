"""Back up W6 and repeat its 3600 optimizer updates on the original frozen samples."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

OUT=Path(__file__).resolve().parent
STUDY=OUT.parents[1]
SURVEY=STUDY/"survey"
DIP=Path("C:/Users/David/University/Diplom")
RL=DIP/"results/RL90-2steps"


def digest(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def prepare():
    base=RL/"wave6"
    seal=read(base/"seal.json")
    for n,h in seal["files"].items():
        if digest(base/n)!=h:raise RuntimeError(f"Registered inference dependency differs: {n}")
    # Compressed, byte-exact recovery of the shared 235 MB dictionary is already supplied
    # by the repository. Store its checked representation once in this independent archive.
    assets={(base/n).resolve() for n in seal["files"] if not n.endswith("paths.bin")}
    assets.update(RL/n for n in ("wave6/seal.json","wave6-plan.json","wave6-decision.json","wave6-candidates.json",
        "wave6-control/episodes.json","wave6-control/summary.json","wave1/paths.bin.xz","survey/opening-fit.json",
        "survey/identity.pt","survey/fit_opening.py","survey/opening-samples.json"))
    saved={}
    arc=OUT/"rollback.zip"
    with ZipFile(arc,"x",compression=ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(assets):
            n=p.relative_to(DIP).as_posix()
            z.write(p,n);saved[n]=digest(p)
    with ZipFile(arc) as z:
        for n,h in saved.items():
            with z.open(n) as f:
                if file_digest(f,"sha256").hexdigest()!=h:raise RuntimeError(n)
    save(OUT/"reference-sha256.json",dict(backup_sha256=digest(arc),backup=saved,seal=seal["files"],
        inputs={n:digest(SURVEY/"opening-data"/n) for n in ("train.bin","check.bin")}))


def fit():
    if not (OUT/"rollback.zip").is_file() or not (OUT/"reference-sha256.json").is_file():raise ValueError("Missing backup")
    sys.path.insert(0,str(SURVEY))
    import fit_opening
    target=OUT/"trained"
    target.mkdir(exist_ok=False)
    shutil.copyfile(SURVEY/"identity.pt",target/"identity.pt")
    fit_opening.HERE=target
    # fit_opening.OUT continues to point at the read-only registered sample files.
    fit_opening.fit(3600)
    checks={n:dict(original=digest(SURVEY/n),new=digest(target/n)) for n in ("opening.pt","opening-fit.json")}
    save(OUT/"fit-check.json",checks)
    print(checks,flush=True)


if __name__=="__main__":
    action=sys.argv[1]
    {"prepare":prepare,"fit":fit}[action]()
