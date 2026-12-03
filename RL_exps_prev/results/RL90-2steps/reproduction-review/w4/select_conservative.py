"""Repeat the original threshold selection on 200 separate maps, using the independently trained candidate."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE/"parents/conservative-root"
C=ROOT/"results/E-0016/prev-two/conservative"
sys.path.insert(0,str(ROOT))
def main():
    import torch
    ce=import_module("results.E-0016.prev-two.cautious_eval")
    ce.ProcessPoolExecutor=lambda _,**kw:ProcessPoolExecutor(max_workers=1,**kw)
    s=ce.run("select",ce.THRESHOLDS,C/"candidate.pt")
    metrics=s["summaries"]
    winner=max(range(len(metrics)),key=lambda i:(metrics[i]["early_success"],sum(metrics[i]["reached_tiers"][2:]),-metrics[i]["edits"]))
    pack=torch.load(C/"candidate.pt",map_location="cpu",weights_only=True)
    pack["threshold"]=ce.THRESHOLDS[winner]
    target=C/"frozen.pt";torch.save(pack,target)
    out=dict(candidate=sha256((C/"candidate.pt").read_bytes()).hexdigest(),selected=winner,threshold=pack["threshold"],sha256=sha256(target.read_bytes()).hexdigest(),summaries=metrics)
    (HERE/"parents/conservative-selection.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out["candidate"],out["selected"],out["sha256"],flush=True)
if __name__=="__main__":main()

