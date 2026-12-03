"""Combine a trained F rule and a calibrated R correction at disjoint first sites."""
import argparse
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("fuel");p.add_argument("repair");p.add_argument("out");a=p.parse_args()
    f=json.loads((HERE/a.fuel).read_bytes());r=json.loads((HERE/a.repair).read_bytes())
    assert f["type"]=="composed" and r["type"] in ("sign","proof")
    f.update(repair=r,components=[a.fuel,a.repair])
    (HERE/a.out).write_text(json.dumps(f,indent=2,ensure_ascii=False),encoding="utf8")
