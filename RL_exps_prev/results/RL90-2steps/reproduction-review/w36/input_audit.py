"""Compare every file that supplied training states or labels with its archived bytes."""
import hashlib
import json
import zipfile
from prepare import DIPLOM, ORIGINAL, OUT, WIT, sha, write


def main():
    result={}
    with zipfile.ZipFile(WIT/"supervision-samples.zip") as archive:
        actual={p.relative_to(ORIGINAL).as_posix() for p in (ORIGINAL/"samples").glob("*")}
        assert actual==set(archive.namelist())
        for name in sorted(actual):
            with archive.open(name) as f:
                digest=hashlib.file_digest(f,"sha256").hexdigest()
            assert sha(ORIGINAL/name)==digest
            result[name]=digest
    original=json.loads((WIT/"source-provenance.json").read_bytes())
    core={k:dict(expected=v,actual=sha(DIPLOM/k)) for k,v in original["files"].items()}
    write(OUT/"input-audit.json",dict(members=result,archive=sha(WIT/"supervision-samples.zip"),
                                      current_sources=core,environment=original["environment"]))
    print(len(result),"complete shard files exact")


if __name__=="__main__":
    main()
