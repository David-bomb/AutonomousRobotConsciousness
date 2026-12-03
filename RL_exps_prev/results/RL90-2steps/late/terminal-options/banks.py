"""Pre-register the disjoint fitting, calibration and independent training banks."""
from hashlib import sha256
from importlib import util
import itertools,json,os,sys
from pathlib import Path
ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
HERE=Path(__file__).resolve().parent;SUITE=ROOT/"results/RL90-2steps";DATA=ROOT/"results/E-0016"
SOURCE=DATA/"sequence/spatial/large.jsonl"
DIAG=HERE/'original-diagnostic.zip'
if not DIAG.exists():DIAG=HERE.parents[1]/"diplom-rl90/late-physical-routes.zip"
RANGES={"original":(0,600),"fit":(6800,8300),"cal":(8800,9000),"extra":(9300,10100)}
SEEDS={"first":791128701,"second":791128702}
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def readrows(p):
    with p.open("rb") as f:yield from map(json.loads,f)
def bank(name):
    if name in RANGES:return list(itertools.islice(readrows(SOURCE),*RANGES[name]))
    return list(readrows(HERE/(name+"-train.jsonl")))
def main():
    parent=sha256((SUITE/"wave9/seal.json").read_bytes()).hexdigest()
    assert parent=="a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca"
    save(HERE/"registration.json",dict(parent=parent,fit_ranges=RANGES,seed=SEEDS,reward="1 iff actual SUCCESS",
          protocol="Construct pairs of actually reached states and compare complete physical returns of route controllers and one action. Select ordinary policy by terminal net with penalty on lost finishes. Calibrate only on cal. Freeze one controller before opening either new hundred. Transfer requires nonnegative differences on both with at least one positive gain.",
          diagnostic_source=sha256(DIAG.read_bytes()).hexdigest()))
    source=ROOT/"results/ARC-dot/source/ARC-stress-100/make_hard_maps.py"
    sp=util.spec_from_file_location("_late_gen",source);g=util.module_from_spec(sp);sys.modules[sp.name]=g;sp.loader.exec_module(g)
    seen={r["geometry"] for f in (DATA/"data/train.jsonl",DATA/"sequence/train.jsonl",SOURCE) for r in readrows(f)}
    result=dict(existing_training=len(seen))
    for name,seed in SEEDS.items():
        g.SEED=seed;rows=list(g.generate());keys={r["geometry"] for r in rows}
        assert len(keys)==len(rows)==100 and not seen.intersection(keys)
        seen.update(keys)
        for r in rows:r["name"]=f'late-train-{seed}-{r["name"]}';assert g.geometry(r["grid"])==r["geometry"]
        p=HERE/(name+"-train.jsonl");p.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows),encoding="utf8",newline="\n")
        result[name]=dict(seed=seed,n=100,overlap=0,sha256=sha256(p.read_bytes()).hexdigest())
    save(HERE/"bank-audit.json",result);print(result,flush=True)
if __name__=="__main__":main()
