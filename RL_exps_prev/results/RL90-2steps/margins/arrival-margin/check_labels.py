"""Reconstruct named physical training prefixes and signed site labels from the final DLLs."""
import json
import numpy as np
from banks import HERE,rows,put,sha
from collect import CHUNK,SAMPLES,one,signs
import torch


def main():
    torch.set_num_threads(1)
    bank=rows("fit");report=[]
    for idx in (0,25,50,75,103,311,701,1555):
        off=idx//CHUNK*CHUNK
        store=SAMPLES/f"states-{off:04}.npz"
        records=json.loads(store.with_suffix(".json").read_bytes())["maps"]
        prior=sum(r["states"] for r in records[:idx-off])
        sample={k:[] for k in ("x","mask","y","image","perm")}
        r=one(idx,bank[idx],sample)
        assert r==records[idx-off]
        batch=signs(sample.pop("image"),sample.pop("perm"))
        sl=slice(prior,prior+len(batch))
        with np.load(store) as z:
            for key in ("x","mask","y"):
                assert np.array_equal(z[key][sl],np.stack(sample[key])),(idx,key)
            maximum=float(abs(z["sign"][sl]-batch).max())
            assert maximum<.001
        report.append(dict(index=idx,geometry=r["geometry"],states=len(batch),max_spatial_delta=maximum))
    put(HERE/"label-replay.json",dict(teacher=sha(HERE/"margin_teacher.dll"),observer=sha(HERE/"margin_view.dll"),
        maps=report,compared=sum(r["states"] for r in report)))
    print("replayed labels",sum(r["states"] for r in report))


if __name__=="__main__":main()
