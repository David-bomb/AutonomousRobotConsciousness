"""Check the frozen family ABI on an invented rectangle, without native trips."""
import json
import numpy as np
import torch

from policy_impl import HERE,FAMILIES,BlindView,load_family_predictor,geometry_features


def main():
    source=HERE/"runs/H12/frozen.pt"
    predict_family=load_family_predictor(source)
    raw=np.array([list(r) for r in ("?##??R.","?.#.?#.","?A...#?","?F#..??","??.B???")])
    reference=None
    worst=0.
    for k in range(4):
        for flip in range(2):
            cells=np.rot90(raw,k)
            if flip:
                cells=cells[:,::-1]
            py,px=map(int,np.argwhere(cells=="A")[0])
            gy,gx=map(int,np.argwhere(cells=="B")[0])
            memory=tuple("".join(row) for row in cells)
            v=BlindView(memory,tuple("".join(row) for row in cells[py-1:py+2,px-1:px+2]),
                        (px,py),gx-px,gy-py,None,None,None,None)
            probs=predict_family(v)
            assert tuple(probs)==FAMILIES and abs(sum(probs.values())-1)<1e-5
            values=np.array(list(probs.values()))
            if reference is None:
                reference=values
            worst=max(worst,float(np.max(np.abs(values-reference))))
    if worst>1e-5:
        raise RuntimeError(f"D4 invariance failed on the rectangle: {worst}")
    a=torch.load(HERE/"runs/H11-r1/teacher.pt",map_location="cpu",weights_only=True)
    b=torch.load(source,map_location="cpu",weights_only=True)
    unchanged=[k for k in a if not k.startswith("select.")]
    assert all(torch.equal(a[k],b[k]) for k in unchanged)
    change=max(float((a[k]-b[k]).abs().max()) for k in a if k.startswith("select."))
    assert change>0
    report=dict(probabilities=len(reference),transforms=8,max_d4_error=worst,
                frozen_nonselector_tensors=len(unchanged),selector_max_change=change)
    (HERE/"runs/H12/api-check.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()

