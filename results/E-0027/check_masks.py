"""Confirm ablation holds gates, targets and admissible moves identical on held T00 views."""
import numpy as np
from run_rooms import (HERE,RUN,TRAIN,J,bank,read,new_head,Policy,selected,level,
                       Environment,MOVES,BlindView,save,digest,codes)

def run():
    out=RUN/"Q07M";out.mkdir(exist_ok=False)
    save(out/"inputs.json",dict(code=codes(),checker=digest(HERE/"check_masks.py"),weight=digest(selected())))
    hold=set(read(RUN/"Q01/split.json")["hold"])
    traces={t["name"]:t for p in sorted(J.glob("shard-*.json")) for t in read(p) if t["name"] in hold}
    rows=[]
    for c in bank(TRAIN):
        if c["name"] not in hold:continue
        commands=traces[c["name"]]["moves"];env=Environment(level(c))
        a=Policy(new_head(selected()));b=Policy(new_head(selected()),True)
        indices=set(np.linspace(0,len(commands)-1,min(24,len(commands)),dtype=int))
        for i,k in enumerate(commands):
            if i in indices:
                view=BlindView.observe(env.view);oa,da=a.inputs(view);ob,db=b.inputs(view)
                gate_ok=(da is None)==(db is None)
                mask_ok=target_ok=nongraph_ok=neutral_ok=None
                if da is not None and db is not None:
                    mask_ok=np.array_equal(da[2],db[2]);target_ok=da[3:]==db[3:]
                    nongraph_ok=np.array_equal(da[0][:,5:],db[0][:,5:]) and np.array_equal(da[1],db[1])
                    neutral_ok=bool((db[0][:,:5]==0).all())
                rows.append(dict(name=c["name"],step=i,base_ok=oa==ob,gate_ok=gate_ok,active=da is not None,
                                 mask_ok=mask_ok,target_ok=target_ok,nongraph_ok=nongraph_ok,neutral_ok=neutral_ok,
                                 switched=a.decision(view)!=b.decision(view)))
            env.step(MOVES[int(k)])
    save(out/"rows.json",rows)
    summary=dict(n=len(rows),admitted=sum(r["active"] for r in rows),
                 switched=sum(r["switched"] for r in rows),
                 errors=sum(any(r[k] is False for k in ("base_ok","gate_ok","mask_ok","target_ok","nongraph_ok","neutral_ok")) for r in rows))
    save(out/"summary.json",summary);print(summary,flush=True);assert summary["errors"]==0

if __name__=="__main__":run()
