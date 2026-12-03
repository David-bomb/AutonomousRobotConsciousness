"""Verify every derived tile against complete training geometry and check distance consistency."""
from collections import Counter
import argparse
import json
import numpy as np
from atlas_data import DEST
from global_atlas import HERE
from motif_routes import inferred,network

LOOKUP=np.frombuffer(b"?#.FRB",np.uint8)


def main(begin,end):
    counts=Counter()
    for i in range(begin,end):
        with np.load(DEST/f"{i:05}.npz") as z:
            images,truth,dist=z["image"],z["actual"],z["distances"]
        h,w=np.nonzero(truth!=6)
        h,w=int(h.max())+1,int(w.max())+1
        gy,gx=np.argwhere(truth==5)[0];goal=int(gy*w+gx)
        expected=np.isin(truth[:h,:w],(2,3,4,5))
        for j,img in enumerate(images):
            obs=tuple(row.tobytes().decode() for row in LOOKUP[img[:h,:w]])
            raw=inferred(obs,goal);assert raw is not None
            inferred_types=np.frombuffer(raw,np.uint8).reshape(h,w)
            sure=inferred_types!=ord("?")
            roads=inferred_types!=ord("#")
            assert np.all(roads[sure]==expected[sure]),(i,j,np.argwhere(sure&(roads!=expected)).tolist())
            new=sure&(img[:h,:w]==0)
            counts["snapshots"]+=1;counts["implied_road"]+=int((new&roads).sum());counts["implied_wall"]+=int((new&~roads).sum())
            if j==0:
                sites,ds=network(obs,goal)
                for k in range(3):
                    derived=(ds[2*k:2*k+2].min(0) if k<2 else ds[4]).reshape(h,w)
                    actual=dist[k,:h,:w]
                    assert np.all(derived[actual<255]>=actual[actual<255]),(i,k)
                counts["distance_maps"]+=1
        counts["geometries"]+=1
    (HERE/f"lattice-audit-{begin}-{end}.json").write_text(json.dumps(counts,indent=2),encoding="utf8")
    print(dict(counts),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();main(a.begin,a.end)
