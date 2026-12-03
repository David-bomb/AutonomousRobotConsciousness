"""Repeat the path dictionary and the two historical action heads from their training inputs."""
from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile


OUT = Path(__file__).resolve().parent
LAB = OUT.parents[1]
SURVEY = LAB/"survey"
DIP = Path("C:/Users/David/University/Diplom")
sys.path.insert(0,str(SURVEY))


def digest(path):
    with path.open("rb") as f:
        from hashlib import file_digest
        return file_digest(f,"sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


def main():
    reference = {str(p):digest(p) for p in (SURVEY/"path-pilot.pt",SURVEY/"path-head.pt",
        SURVEY/"path-pilot.json",SURVEY/"path-head.json",LAB/"wave1/selection.json",
        LAB/"wave1/seal.json",DIP/"results/RL90-2steps/wave1-control/episodes.json",
        DIP/"results/RL90-2steps/wave1-control/summary.json",LAB/"wave1/paths.bin.xz",
        SURVEY/"paths.json")}
    backup = OUT/"rollback.zip"
    with ZipFile(backup,"x",compression=ZIP_DEFLATED,compresslevel=1) as archive:
        for n in reference:
            archive.write(n,Path(n).name)
    with ZipFile(backup) as archive:
        if any(sha256(archive.read(Path(n).name)).hexdigest()!=h for n,h in reference.items()):
            raise RuntimeError("Backup does not restore the reference files")
    save(OUT/"reference-sha256.json",reference)
    import fit_paths
    import fit_head
    fit_paths.HERE = OUT
    fit_paths.main()
    checks = {"paths.bin":{"old":digest(SURVEY/"paths.bin"),"new":digest(OUT/"paths.bin")}}
    for name, samples, steps in (("path-pilot.pt",["samples1"],800),
                                  ("path-head.pt",["samples1","samples2"],1200)):
        fit_head.fit(Namespace(samples=samples,steps=steps,model=str(OUT/name)))
        checks[name] = {"old":digest(SURVEY/name),"new":digest(OUT/name)}
        meta=Path(name).with_suffix(".json")
        checks[str(meta)] = {"old":digest(SURVEY/meta),"new":digest(OUT/meta)}
        save(OUT/"fit-check.json",checks)
    print(checks,flush=True)


if __name__=="__main__":main()
