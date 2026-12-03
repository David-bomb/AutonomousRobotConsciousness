"""Reconstruct the frozen experiment in a separate folder, including the simulator used in the run."""
import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/"maze/environment.py").exists()),Path("C:/Users/David/University/Diplom"))
STUDY=ROOT/"results/RL90-2steps"
SEALS={4:"51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3",
       6:"716d7681cf56f17d09a95040a70a5ab722061b16c58694127d721501d26b344f",
       9:"a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca",
       36:"c5a90f724ff63a6578e45aa59231a474138775e5b0f3aeccb55552be663f0fa3"}


def checksum(data):
    return sha256(data).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("destination",type=Path)
    ap.add_argument("--wave",type=int,choices=sorted(SEALS),default=4)
    args=ap.parse_args()
    dest=args.destination.resolve()
    if dest==ROOT.resolve():raise ValueError("Choose a separate replay folder")
    wave=f"wave{args.wave}"
    spec=STUDY/wave/"seal.json"
    if checksum(spec.read_bytes())!=SEALS[args.wave]:raise ValueError("Unexpected frozen policy")
    manifest=json.loads(spec.read_bytes())
    targets={str((spec.parent/path).resolve().relative_to(ROOT.resolve()).as_posix()):h for path,h in manifest["files"].items()}
    targets[f"results/RL90-2steps/{wave}/seal.json"]=SEALS[args.wave]
    conditions=STUDY/f"{wave}-control/conditions.json"
    if args.wave==36 and not conditions.exists():
        conditions=STUDY/"wave9-control/conditions.json"
    expected=json.loads(conditions.read_bytes())
    for name,h in expected["evaluator"].items():targets["results/RL90-2steps/verify/"+name]=h
    # Bank digests use normalized newlines in the independent evaluator.
    from importlib.util import spec_from_file_location,module_from_spec
    file=STUDY/"verify/audit.py";s=spec_from_file_location("wave4_replay_bank_spec",file);audit=module_from_spec(s);s.loader.exec_module(audit)
    banks={path:h for path,h in [audit.TRAIN,*audit.BANKS.values()]}
    for path,h in manifest["extra_train"].items():banks[(spec.parent/path).resolve().relative_to(ROOT.resolve()).as_posix()]=h
    with ZipFile(STUDY/"wave1-runtime.zip") as z:
        for name,h in {**targets,**banks}.items():
            path=ROOT/name;out=dest/name;is_bank=name in banks
            def valid(b):return checksum(b.replace(b"\r\n",b"\n") if is_bank else b)==h
            if out.exists():
                if not valid(out.read_bytes()):raise ValueError(f"Existing replay file differs: {out}")
                continue
            b=path.read_bytes() if path.is_file() else b""
            if not valid(b):
                if name.endswith("/survey/paths.bin"):
                    b=lzma.decompress((STUDY/"wave1/paths.bin.xz").read_bytes())
                elif name in z.namelist():
                    b=z.read(name)
                if not valid(b) and name.endswith((".py",".json")):
                    b=b.replace(b"\r\n",b"\n")
            if not valid(b):raise ValueError(f"Source does not match registration: {name}")
            out.parent.mkdir(parents=True,exist_ok=True)
            with out.open("xb") as f:f.write(b)
    print("Reconstructed",len(targets),"registered runtime files and",len(banks),"checked banks in",dest)


if __name__=="__main__":main()
