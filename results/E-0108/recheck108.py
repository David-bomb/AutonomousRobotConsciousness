"""Replay three existing online batches from full confirmed predecessor, with no writes to the training tree."""
from pathlib import Path
import json
from train108 import (I,F,D,BR,STEPS,MAN,engine,read,digest,sha,pack,pinned,check,Store,decode,
    config,fingerprint,TR,registration,bind,init,restore,train_block,freeze,parts,require_strict)
from check108 import archived
from resume108 import restore as restore_revision

def main():
    e=engine(True)
    check(TR.read_bytes()==pack(registration()),"Registration")
    evidence={}
    for tag in BR:
        label=tag+"-archive"
        folder=I/"runs"/label
        log=Store(folder/"generations",label,digest(TR),STEPS[tag])
        head=log.recover()
        check(head.key==read(folder/"closed.json")["key"] and not log.rejected,"Complete chain")
        original=archived(tag)
        v=read(I/"verified"/(label+".json"))
        g=v["points"]["131072"]["vs_archive"]["changes"]["rides"]["first"]
        marks=[("divergence",g)]
        if tag=="R34":marks.append(("flat",150))
        for test,i in marks:
            j=next(j for j,r in enumerate(log.frames) if r.end["groups"]>=i)
            a,b=log.frames[j-1:j+1]
            first=decode((a.folder/"state.pt").read_bytes(),a.receipt)
            last=decode((b.folder/"state.pt").read_bytes(),b.receipt)
            l=init(e,tag,"archive")
            budget=b.receipt["budget"]
            q,h=restore_revision(e,l,first,tag,"archive",budget)
            q.begin_block(config(tag,"archive",budget))
            segment=train_block(e,l,q,h,budget)
            require_strict(e.torch)
            result=freeze(e.torch,l,q,h)
            check(parts(result)==parts(last) and segment==(b.folder/"groups.jsonl").read_bytes(),"Divergence after restore")
            rows=[json.loads(line) for line in segment.splitlines()]
            diff=max((first["net"][k]-last["net"][k]).abs().max().item() for k in first["net"])
            report=dict(predecessor=a.key,replayed=b.key,parts=parts(result),tape=sha(segment),first=a.end["groups"]+1,last=b.end["groups"],
                delta={k:b.end[k]-a.end[k] for k in a.end},max_weight_change=diff,budget=budget,fit=rows[-1]["fit"])
            if test=="flat":
                check(all(x==0 for x in rows[-1]["fit"]["norms"]) and diff>0 and
                    rows[-1]["fit"]["nonzero_advantages"]==0 and report["delta"]["updates"]==4,"Momentum")
            else:
                x,y=original[i-1],rows[i-a.end["groups"]-1]
                check(y["group"]==i and x["task"]==y["task"],"First mismatch ID")
                k=next(k for k in range(4) if x["rides"][k]!=y["rides"][k])
                old,new=x["rides"][k],y["rides"][k]
                t=next(t for t,(r,s) in enumerate(zip(old["commands"],new["commands"])) if r!=s)
                report["first_difference"]=dict(group=i,ride=k+1,task=x["task"],name=old["name"],command=t+1,
                    old_action=old["commands"][t],new_action=new["commands"][t],old_steps=old["steps"],new_steps=new["steps"],
                    old_status=old["status"],new_status=new["status"])
            evidence[tag+"-"+test]=report
            print(tag,test,report["delta"],diff,report.get("first_difference"),flush=True)
    bind(I/"diagnostics.json",dict(script=digest(Path(__file__)),recovery=digest(I/"recovery.json"),registration=digest(TR),matches=evidence,
         scope="In-memory replay of three fitted blocks. No new training branch. A matching local replay is not proof of the entire chain."))
if __name__=="__main__":main()
