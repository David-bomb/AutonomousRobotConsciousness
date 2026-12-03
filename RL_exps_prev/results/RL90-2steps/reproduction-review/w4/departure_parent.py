"""Re-fit reserve and then phase on 80 training starts each, using the newly selected conservative scorer."""
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
CLEAN=HERE/"clean"
OUT=HERE/"parents/departure"
ROOT=HERE/"parents/conservative-root"
PHASE=HERE/"parents/departure-root"
def sha(p):return sha256(p.read_bytes()).hexdigest()
def copy_exact(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if sha(dst)!=sha(src):raise FileExistsError(dst)
    else:shutil.copyfile(src,dst)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for n in ("baseline.py","replay_frozen.py","train_release.py","departure_v2.py","release_phase.py","phase.dll","lattice.dll","survey-v2.dll"):
        copy_exact((LAB/"departure" if n in ("baseline.py","replay_frozen.py","train_release.py") else CLEAN/"results/RL90-2steps/departure")/n,OUT/n)
    for rel in json.loads((HERE/"backup/inventory.json").read_bytes()):
        if rel.startswith("maze/") or rel.startswith("results/E-0016/") and rel.endswith((".py",".dll")):
            copy_exact(CLEAN/rel,PHASE/rel)
    copy_exact(CLEAN/"results/E-0016/data/train.jsonl",PHASE/"results/E-0016/data/train.jsonl")
    copy_exact(ROOT/"results/E-0016/prev-two/conservative/frozen.pt",PHASE/"results/verification-rl80/wave3-conservative/model.pt")
    env=dict(os.environ,DIPLOM_ROOT=str(PHASE),PYTHONPATH=str(PHASE),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    for stage in ("reserve","phase"):
        result=OUT/(stage+"-episodes.json")
        if not result.exists():
            if stage=="reserve":
                # Original parser opens this key for both commands. population('reserve', initial) never reads initial.
                assert not (OUT/"train-reserve-weights.json").exists()
                (OUT/"train-reserve-weights.json").write_text('{"weights": null}',encoding="utf8")
            subprocess.run([sys.executable,"-X","utf8","-B",str(OUT/"train_release.py"),stage,"--workers","1","--output",str(result)],env=env,check=True)
        z=json.loads(result.read_bytes())
        if stage=="reserve":
            pack=dict(weights=z["weights"],selected=z["winner"],source="train-reserve")
        else:
            pack=dict(mode=z["mode"],weights=z["weights"],index=z["winner"],source="train-phase")
        target=OUT/("train-"+stage+"-weights.json");target.write_text(json.dumps(pack),encoding="utf8")
        print(stage,z["winner"],sha(target),flush=True)
if __name__=="__main__":main()

