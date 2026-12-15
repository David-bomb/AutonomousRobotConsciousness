"""Extract independent development trajectories for verifying a newly packaged entry."""
import argparse
import json
from prepare_wave3 import HERE,SURVEY,put


def main(wave):
    choice=json.loads((HERE/f"wave{wave}-decision.json").read_bytes())["promoted"]
    if not choice:raise ValueError("No selected policy")
    if wave in (6,7):
        family,i=choice
        version={"grammar":"path-grammar","paired":"paired-actor","switch":"physical-switch"}.get(family,family)
        folder=SURVEY/"action-search"/version/"dev"
        logs=[json.loads(p.read_bytes()) for p in sorted(folder.glob(f"*.{i}.json"))]
    elif wave in (11,13,14):
        directory={11:"probe-central",13:"opening-central",14:"origin-central"}[wave]
        if wave==14:choice="rank-mid"
        source=[json.loads(p.read_bytes()) for p in sorted((HERE/directory/"dev").glob("*.json"))]
        logs=[dict(geometry=r["geometry"],**r["runs"][choice]) for r in source]
    elif (HERE/f"transfer-runs-{wave}"/"dev").is_dir():
        source=[json.loads(p.read_bytes()) for p in sorted((HERE/f"transfer-runs-{wave}"/"dev").glob("*.json"))]
        logs=[dict(geometry=r["geometry"],**r["runs"][choice]) for r in source]
    else:raise ValueError(wave)
    assert len(logs)==len({r["geometry"] for r in logs})==100
    assert all(len(bytes.fromhex(r["actions"]))==r["steps"] for r in logs)
    out=HERE/f"wave{wave}/development-actions.jsonl"
    put(out,b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in logs))
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("wave",type=int);main(p.parse_args().wave)
