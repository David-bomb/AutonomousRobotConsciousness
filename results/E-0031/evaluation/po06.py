"""Verify the frozen PO03 inputs and run the registered PO06 once on the pinned dev bank."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

arm=Path(__file__).resolve().parents[1]
root=arm.parents[1]
ev=arm/"evaluation"
run_id="PO06-dev-replay"
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def save(path,data):
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,indent=2)

def load(path):
    return json.loads(path.read_bytes())

card=root/"docs/experiments/E-0031-paired-options.md"
doc=(arm/"evaluation/handoff.md").read_text(encoding="utf-8")
assert run_id in card.read_text(encoding="utf-8") and run_id in doc
dev=root/"results/E-0018/data/dev.jsonl"
ref=arm/"runs/PO03/episodes.jsonl"
weights=arm/"runs/PO02/final.pt"
actor=arm/"policy_impl.py"
official=arm/"replay_dev.py"
meta=load(arm/"runs/PO03/manifest.json")
want={root/n:h for n,h in meta["source"].items()}
assert load(arm/"source-lock.json")==meta["source"]
want.update({dev:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
   ref:"17fe337b9f267f5ddede957123679ae9e2d58375331dd389dee6d4bfec3bc694",
   weights:"9fecdb9f54d15078334ef73b420545a089b25c5ce482baa3384c62cf2281f8e3",
   root/"results/E-0021/conditional/runs/G05-u12.pt":meta["frozen"]["G"],
   root/"results/E-0020/completion/runs/before.pt":meta["frozen"]["C"],
   official:sha(official)})
assert meta["weights"]==want[weights] and meta["bank"]==want[dev] and want[weights] in doc and want[ref] in doc
assert all(sha(p)==h for p,h in want.items())
assert not (arm/"runs"/run_id).exists()
os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
save(ev/"po06-inputs.json",dict(id=run_id,started=time.time(),sha256={p.relative_to(root).as_posix():h for p,h in want.items()},
    seed=0,threads=1,device="cpu",torch=torch.__version__,driver=sha(Path(__file__)),registration=sha(card)))
sys.argv=[str(official),"--registered-id",run_id]
runpy.run_path(str(official),run_name="__main__")
out=arm/"runs"/run_id
assert all(sha(p)==h for p,h in want.items())
summary=load(out/"summary.json")
save(ev/"po06-verified.json",dict(**summary,trajectory_sha=sha(out/"episodes.jsonl"),verified=time.time()))
print(summary)
