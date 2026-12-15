"""Content-addressed registration and a standalone archive of the local policy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("cfg")
    ap.add_argument("selection")
    args=ap.parse_args()
    files=[HERE/"scorer.py",HERE/"structured.py",HERE/args.cfg.partition("@")[0]]
    files.extend(sorted((HERE/"spatial").glob("*.*")))
    files.extend(HERE.parent/"departure"/p for p in ["departure_v2.py","survey-v2.cpp","survey-v2.dll",
                                                     "train-reserve-weights.json"])
    if args.cfg.partition("@")[0].endswith(".post"):
        files.extend([HERE/"post_policy.py",HERE/"spatialq3.json"])
        files.extend(HERE.parent/"survey"/p for p in
                     ["paths.bin","paths.json","paths.cpp","joint_paths.cpp","posterior.cpp","posterior.dll"])
    hashes={p.relative_to(HERE.parent).as_posix():digest(p) for p in files}
    external=[ROOT/"results/verification-rl80/wave3-conservative/model.pt"]
    external.extend(ROOT/"results/E-0016/prev-two"/p for p in ["cautious_policy.py","cautious_geometry.dll",
                                                              "early_policy.py","adapter.py"])
    external.extend(ROOT/"results/E-0016"/p for p in ["geometry.dll","policy.py"])
    path=HERE/(args.tag+".zip")
    with ZipFile(path,"w") as z:
        for p in sorted(files):
            member=ZipInfo(p.relative_to(HERE.parent).as_posix(),(2026,1,1,0,0,0))
            member.compress_type=ZIP_DEFLATED
            with p.open("rb") as src,z.open(member,"w") as dst:
                shutil.copyfileobj(src,dst,length=1024*1024)
    report=dict(config=args.cfg,selection=args.selection,selection_sha256=digest(HERE/args.selection),
                local=hashes,archive_sha256=digest(path),
                external={p.relative_to(ROOT).as_posix():digest(p) for p in external})
    (HERE/(args.tag+".json")).write_text(json.dumps(report,indent=2))
    print(report["archive_sha256"])
if __name__=="__main__":
    main()
