"""Cache tree-direction labels on completed shared demonstrations before early weights exist."""
import argparse
from collections import Counter
import time

import numpy as np
from demos import register
from train import (ARCHIVE, HERE, STUDY, MOVES, Environment, Status, TreeEvidence, Evidence,
                   data, digest, geometry_sample, get_sets, json_write)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",action="store_true",help="Wait for pending shared shards.")
    args=parser.parse_args()
    rows=get_sets()[0]["sensor-demo"]
    tree,geo=TreeEvidence(),Evidence()
    out=HERE/"geometry"
    out.mkdir(exist_ok=True)
    register()
    waiting=set(range(0,len(rows),10))
    while waiting:
        progress=False
        for start in sorted(waiting):
            batch=STUDY/"shared/cache"/f"clean-{start:04d}.json"
            if not batch.exists():continue
            receipt=data.read(batch)
            assert len(receipt)==10
            for r,rec in zip(rows[start:start+10],receipt,strict=True):
                assert r["name"]==rec["map"]
                target=out/(r["name"]+".npz")
                if target.exists():
                    with np.load(target) as z:assert str(z["geometry"])==r["geometry"] and str(z["source"])==digest(batch)
                    continue
                env=Environment(data.level(r),health_period=2)
                past=None,None
                samples=[]
                steps=[]
                script=list(map(int,rec["actions"]))
                for a in script:
                    if env.status!=Status.RUNNING or env.steps>=50 or (env.refuels and env.repairs):break
                    v=env.view
                    block=geometry_sample(r,env,past,tree,geo)
                    if block is not None:
                        samples.append(block)
                        steps.append(env.steps)
                    past=v.fuel_distance,v.repair_distance
                    env.step(MOVES[a])
                xs,ys,mask,legal,urgent=zip(*samples) if samples else ([],[],[],[],[])
                tmp=target.with_suffix(".pending")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream,steps=np.asarray(steps),x=np.asarray(xs).reshape(-1,8,6),
                        y=np.asarray(ys,bool).reshape(-1,8),mask=np.asarray(mask,bool).reshape(-1,8),
                        legal=np.asarray(legal,bool).reshape(-1,8),urgent=np.asarray(urgent,dtype=np.int8),
                        geometry=r["geometry"],script=np.asarray(script,np.int8),source=digest(batch))
                tmp.replace(target)
            waiting.remove(start)
            progress=True
            print("demo geometry",len(rows)-10*len(waiting),"/",len(rows),flush=True)
        if not args.wait:break
        if not progress and waiting:time.sleep(15)
    if not waiting:
        counts=Counter()
        for r in rows:
            with np.load(out/(r["name"]+".npz")) as z:
                counts[r["tier"]]+=len(z["steps"])
        json_write(HERE/"geometry.json",dict(maps=len(rows),samples=dict(counts),demo_protocol=digest(HERE/"demo-protocol.json"),
            sources={name:digest(ARCHIVE/name) for name in ("tree_paths.dll","geodesic_evidence.dll")}))

if __name__=="__main__":
    main()
