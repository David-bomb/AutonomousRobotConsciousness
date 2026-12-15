"""Retrospective training-bank mechanism: stop intervention immediately after the first changed action."""
from common import HERE,read,write,env,step,q9,Status,sha
from audit import Ledger
from collections import Counter
import json
import numpy as np

def main():
    counts=Counter();changed=[];stage="pick";mode="connected/both2"
    for line in (HERE/"pick.jsonl").read_bytes().splitlines():
        row=json.loads(line);stored=read(HERE/"trips-pick"/(row["name"]+".json"))
        base=stored["routes"][stored["chosen"]["wave9"]];full=stored["routes"][stored["chosen"][mode]]
        if not full["events"]:
            single=base;assert full["actions"]==base["actions"]
        else:
            event=full["events"][0];t=event["step"]-1;p=HERE/"single-pick"/(row["name"]+".json")
            if not p.exists():
                e=env(row);previous=(None,None);seq=list(base["actions"][:t])
                for c in seq:previous=step(e,int(c))
                assert event["previous"]==list(previous)
                chosen=event["chosen"];seq.append(str(chosen));previous=step(e,chosen)
                while e.status is Status.RUNNING:
                    a=int(np.argmax(q9(e.view,previous)));seq.append(str(a));previous=step(e,a)
                actions="".join(seq);z,_=Ledger(row).replay(actions)
                assert z["outcome"]==e.status.name and z["end"]==[list(e.position),e.fuel,e.health]
                write(p,dict(name=row["name"],geometry=row["geometry"],actions=actions,first_intervention=event,**z))
            single=read(p);changed.append([row["name"],base["outcome"],single["outcome"],full["outcome"]])
            counts["distinct_single_branches"]+=1;counts["replayed_single_steps"]+=len(single["actions"])
        a,b,c=(z["outcome"]=="SUCCESS" for z in (base,single,full))
        counts["initial_w9"]+=a;counts["one_then_w9"]+=b;counts["repeat_connected"]+=c;counts["maps"]+=1
        counts["single_gain_over_w9"]+=b and not a;counts["single_loss_to_w9"]+=a and not b
        counts["single_gains_over_repeated"]+=b and not c;counts["single_losses_to_repeated"]+=c and not b
        counts["baseline_success_lost_after_first_without_further_overrides"]+=a and not b and not c
        counts["baseline_success_restored_by_stopping_after_first"]+=a and b and not c
    write(HERE/"single-pick.json",dict(scope="retrospective pick bank only; all weights and transfer outcomes preserved",
         mode=mode,pick=sha(HERE/"pick-summary.json"),counts=counts,changed=changed))
    print("training-only single intervention",counts,flush=True)
if __name__=="__main__":main()
