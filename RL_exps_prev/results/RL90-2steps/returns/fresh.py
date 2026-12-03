"""Register a genuinely fresh training bank independent of policy selection."""
from hashlib import sha256
from importlib import import_module
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
sys.path.insert(0,str(ROOT))
generator=import_module("results.E-0016.data")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=9298617)
    ap.add_argument("--output",default="fresh-train.jsonl")
    args=ap.parse_args()
    known={r["geometry"] for r in generator.rows(ROOT/"results/E-0016/data/train.jsonl")}
    maps=generator.generate(("returns-independent",args.seed))
    assert len(maps)==100
    assert not known.intersection(r["geometry"] for r in maps)
    assert len({r["geometry"] for r in maps})==100
    path=HERE/args.output
    maps.sort(key=lambda r:sha256(r["geometry"].encode()).hexdigest())
    path.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in maps))
    print(sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=="__main__":
    main()
