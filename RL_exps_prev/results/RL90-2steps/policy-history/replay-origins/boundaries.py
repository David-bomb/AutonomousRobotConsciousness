"""True-grid positive and deliberately broken W9-history controls outside the fitted maps."""
from collections import Counter
from common import HERE,env,Status,step,w9,legal,write,snapshot
from history import Footprint,evaluate
from pilot import rows_for

def run(row,target,change):
    e=env(row);old=(None,None);acts=[];wrong=None
    for j in range(target):
        if e.status is not Status.RUNNING:break
        v=e.view;a=w9(v,old);moves=[k for k in legal(v) if k!=a]
        if change and wrong is None and j>=1 and moves:
            wrong=[j,a,moves[0]];a=moves[0]
        old=step(e,a);acts.append(a)
    z=dict(geometry=row["geometry"],name=row["name"],target=target,changed=wrong,actions=acts,status=e.status.name)
    if e.status is not Status.RUNNING:return z
    v=e.view;flat="".join(e.level.grid).encode();foot=Footprint(v);actual=[list(e.level.start),len(acts),"".join(map(str,acts))]
    z.update(view=snapshot(v),previous=old,actual=actual,limits={})
    for lim in ((6,) if change else (6,12)):
        info=evaluate(flat,v,old,foot,lim);z["limits"][str(lim)]=info
    return z

def main():
    cases=[];counts=Counter()
    for i,r in enumerate(rows_for("boundary",32)):
        for mode,t,changed in (("beyond",7+i%6,False),("forced",3+i%4,True)):
            z=run(r,t,changed);z["mode"]=mode;cases.append(z);k=mode+"/";counts[k+"maps"]+=1
            if z["status"]!="RUNNING":continue
            counts[k+"live"]+=1
            if changed and z["changed"] is None:continue
            if changed:counts[k+"intervened"]+=1
            for bound,h in z["limits"].items():
                prefix=k+bound+"/";counts[prefix+"applicable"]+=h["state"]=="bounded"
                counts[prefix+"generator_original"]+=z["actual"][:2] in h["pairs"]
                counts[prefix+"arbitrary_original"]+=z["actual"][:2] in h["free"]
                counts[prefix+"same_initial_and_time"]+=any(q[:2]==z["actual"][:2] for q in h["matches"])
                counts[prefix+"literal_original"]+=z["actual"] in h["matches"]
                counts[prefix+"some_W9_history"]+=bool(h["matches"]);counts[prefix+"censored"]+=h["censored"]
    write(HERE/"boundary-controls.json",dict(counts=counts,cases=cases));print("boundary controls",counts,flush=True)
if __name__=="__main__":main()
