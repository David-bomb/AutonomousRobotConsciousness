"""Проверить эффект повторов фазы 173 на 960 учебных картах."""
from pathlib import Path
import json
import torch
from collections import Counter
from protocol import HERE,digest,read,SEED,course
from service_postcredit48_v2 import load,SOURCE,BANK
from service_radial47 import policy,state
from service_post48 import rows_of,mask
from retry_candidates import rides
from frontier_data import FOLDER

OUT=HERE/"recover49"
TAGS=("separate",)
PARENTS={"separate":HERE/"runs/grpo-g4-wakeonline48-recover-separate-t25-s95002-wakeonline48/8192"}

from service_sequence49 import expected

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    dst=OUT
    name="wakeonline48"
    tags=TAGS
    weights={k:digest(f/"weights.pt")for k,f in PARENTS.items()}
    for k,f in PARENTS.items():
        rec=read(f/"dev-native-cpu-replay.json")
        assert rec["dev"]==49 and rec["all_records_equal"] and rec["weights"]==weights[k]
    course.register(dst/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),source=name,
        train=digest(FOLDER/"train.json"),measured=digest(BANK/"0/result.json"),screening=digest(HERE/"wakeonline48/selection.json"),helper=digest(HERE/"service_sequence49.py"),rollouts=digest(PARENTS["separate"].parent/"groups.jsonl"),
        collect=digest(HERE/"retry_candidates.py"),seed=SEED,weights=weights,
        design="Frozen CPU diagnostic on the same 960 native train maps. Phase 173 GRPO G4 with independent tuning of 56 weights on lost and stable training starts after the 8192 command budget. Compare real trajectories with first-deviation estimate under the phase 144 policy. No updates, no assessment, no use of dev content for training."))
    original,rows,tapes,_=rows_of(0)
    z,(a,b,reward)=load()
    prev=state(SOURCE)
    stats={}
    selection=read(HERE/"wakeonline48/selection.json")
    groups=[json.loads(line)for line in (PARENTS["separate"].parent/"groups.jsonl").read_bytes().splitlines()]
    visited={p["task"]for p in groups}
    assert len(groups)==37 and sum(t["steps"]for p in groups for t in p["rides"])==groups[-1]["commands"]==8192 and len(visited)==29
    assert all(p["task"]in selection[p["kind"]]for p in groups)
    for tag in tags:
        net=policy(PARENTS[tag]/"weights.pt","cpu")
        assert digest(PARENTS[tag]/"weights.pt")==weights[tag]
        assert all(torch.equal(net.state_dict()[k],v)for k,v in prev.items() if k.startswith("layers."))
        proxy,ref,step,cmd,known=expected(net,z,a,reward)
        assert int((ref>0).sum())==373 and len(proxy)==len(rows)==960
        part=dst/tag
        hashes={}
        group={k:Counter()for k in ("total","fit","remaining","old","new","both","neither","visited","unseen")}
        for start in range(0,960,20):
            if (HERE/"verified-target.json").exists():return
            path=part/f"{start:04d}.json"
            if not path.exists():course.register(path,rides(net,rows[start:start+20],0.,SEED))
            hashes[path.name]=digest(path)
            for i,t in enumerate(read(path),start):
                p=tapes[i]
                assert t["name"]==p["name"]==rows[i]["name"]
                assert t["success"]==(t["status"]=="SUCCESS") and len(t["commands"])==t["steps"]
                j=next((k for k,(u,v)in enumerate(zip(t["commands"],p["commands"]))if u!=v),-1)
                exact=(j==int(step[i])) and (j<0 or int(t["commands"][j])==int(cmd[i]))
                if j<0:assert t==p
                pr=int(proxy[i]>0)
                base=int(ref[i]>0)
                new=t["success"]
                ct=dict(n=1,actual=new,proxy=pr,prior=base,added=(1-base)*new,lost=base*(1-new),changed=int(j>=0),
                        predicted_change=int(step[i]>=0),mismatch=int(not exact),unknown=int(not known[i]),
                        predicted_added=(1-base)*pr,predicted_lost=base*(1-pr),
                        retained_added=(1-base)*pr*new,extra_added=(1-base)*(1-pr)*new,
                        false_pos=pr*(1-new),false_neg=(1-pr)*new,commands=t["steps"])
                task=rows[i]["task_id"]
                k,=[tagname for tagname in ("old","both","new","neither")if task in selection[tagname]]
                assert base==int(k in ("old","both"))
                for key in ("total","remaining" if i%5==0 else "fit",k,"visited"if task in visited else"unseen"):group[key].update(ct)
            if start%200==0:print(name,tag,start,group["total"]["actual"],flush=True)
        assert group["total"]["n"]==960 and group["old"]["n"]==11 and group["visited"]["n"]==29
        assert group["new"]["n"]==25 and group["both"]["n"]==362
        course.register(part/"result.json",dict(registration=digest(dst/"registration.json"),files=hashes,counts=group))
        stats[tag]=dict(counts=group,receipt=digest(part/"result.json"))
        print(tag,dict(group["total"]),flush=True)
    course.register(dst/"result.json",dict(registration=digest(dst/"registration.json"),results=stats))

if __name__=="__main__":main()
