from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
from actor81 import unpack,torch


def get(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]


if __name__=="__main__":
    out=HERE/"evaluation/V81-R";out.mkdir(exist_ok=False);source=HERE/"runs";split=get(source/"M00/split.json");report={}
    for tag,group in (("M03p","pilot"),("M03t","train")):
        d=source/tag;ep=rows(d/"episodes.jsonl");summary=get(d/"result.json")
        assert [r["name"] for r in ep]==[r["name"] for r in split["groups"][group][:summary["N"]]]
        assert all(r["steps"]==len(r["moves"]) and r["reward"]==r["success"]-.0005*min(r["steps"],200) for r in ep)
        with np.load(d/"proof.npz") as raw:x,b,before,after=[raw[k] for k in ("x","base","before","after")]
        probs=[]
        for file in ("initial.pt","u-001.pt"):
            head,scale=unpack(d/file);assert scale==summary["c"]
            with torch.no_grad():z=head(torch.from_numpy(x),torch.from_numpy(b)).numpy().astype(np.float64)
            z=z/.8;w=np.exp(z-z.max(1,keepdims=True));support=np.isfinite(z)
            probs.append(.9*w/w.sum(1,keepdims=True)+.1*support/support.sum(1,keepdims=True))
        err=max(float(abs(probs[0]-before).max()),float(abs(probs[1]-after).max()))
        assert err<1e-5
        report[tag]=dict(n=len(ep),steps=sum(r["steps"] for r in ep),finishes=sum(r["success"] for r in ep),
            physical_delta=float(abs(probs[1]-probs[0]).max()),error=err,reserved=summary["peak_reserved"])
    (out/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(report)
