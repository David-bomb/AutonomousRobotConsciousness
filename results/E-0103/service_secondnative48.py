"""Вторая замена действия после шести способов выбора первой на обязательных объездах обычного train."""
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import random
import torch

from protocol import HERE,digest,course,read,SEED
from service_fullfail48 import verified,allowed_from_view,OUT as BANK,SOURCE,FOLDER
from service_post48 import rows_of
from service_nativefork48 import select as junctions
from service_leaf_training import policy
from policy_impl import MOVES
from teacher_fork_probe import choose_many
from service_secondskills48 import collect,verify_win

OUT=HERE/"secondnative48"
ARMS=("first","later","visit","sample","turn","last")
TRIALS=("post48/0","nativefork48","nocycle48","beforecycle48","cycleall48")

def plan():
    x,(a,b,r)=verified()
    native,rows,tapes,first=rows_of(0)
    assert rows==native and len(rows)==len(tapes)==len(first)==960
    allowed=allowed_from_view(x)
    needed=junctions(x)[-1]
    idx=x["index"]
    gap=x["q"].max(1,keepdim=True).values-x["q"]
    assert gap.shape==r.shape
    out=[]
    registers={k:read(HERE/k/"result.json")["files"]for k in TRIALS}
    count=0
    for i,(row,t) in enumerate(zip(rows,tapes,strict=True)):
        if t["success"]or row["shortest"]==row["feasible_length"]:continue
        assert t["shortest"]==row["feasible_length"]>row["shortest"]
        count+=1
        pos=idx==i
        if r[pos].any():continue
        local=gap[pos]
        valid=allowed[pos]
        refs=a[pos].tolist()
        assert all(int(t["commands"][j])==c for j,c in enumerate(refs))
        choices=[[0,c,ride]for c,ride in enumerate(first[i]["rides"])if c!=refs[0]]
        cyclic=len(refs)<len(t["commands"])
        keys=[TRIALS[0],*(TRIALS[3:]if cyclic else TRIALS[1:3])]
        for key in keys:
            fork=key=="nativefork48"
            f=HERE/key/(f"{i:04d}.json"+(""if fork else ".gz"))
            if fork and not needed[pos.numpy()].any():
                assert f.name not in registers[key]
                continue
            assert registers[key][f.name]==digest(f)
            data=read(f)if fork else json.loads(gzip.decompress(f.read_bytes()))
            assert data["parent"if fork else "task"]==row["task_id"]
            choices.extend(data["trials"if fork else "records"])
        assert len(choices)==len(refs)*7
        assert {(j,c)for j,c,_ in choices}=={(j,c)for j,o in enumerate(refs)for c in range(8)if c!=o}
        assert all(not ride["success"]and ride["actual_return"]==0 and ride["commands"].startswith(t["commands"][:j]+str(c))for j,c,ride in choices)
        options={(j,c):p for j,c,p in choices if p["steps"]>j+1}
        def rank(k):return (float(local[k[0],k[1]]),*k)
        def site(k):
            p=options[k]
            return (-(int(p["refuels"]>0)+int(p["repairs"]>0)),*rank(k))
        def turn(k):
            j,c=k
            if j<1 or not (valid[j,c]and valid[j-1,refs[j-1]]):return False
            v=MOVES[refs[j-1]].value
            return MOVES[c].value not in (v,(-v[0],-v[1]))
        def new(k):
            p=options[k]
            return any(p[f]>0 and t[f]==0 for f in ("refuels","repairs"))
        chosen={}
        for name,keep in (("first",[k for k in options if k[0]==0]),("later",[k for k in options if k[0]>0])):
            if keep:chosen[name]=min(keep,key=rank)
        if options:
            chosen["visit"]=min(options,key=site)
            chosen["sample"]=random.Random(f"E103-secondnative48/{SEED}/{i}").choice(sorted(options))
            turns=[k for k in options if turn(k)]
            if turns:chosen["turn"]=min(turns,key=lambda k:(k[0],*rank(k)))
            added=[k for k in options if new(k)]
            if added:chosen["last"]=min(added,key=lambda k:(-k[0],*rank(k)))
        assert chosen
        out.append((i,row,chosen,options))
    assert count==53 and len(out)==36
    return out

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    if (HERE/"verified-target.json").exists():return
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    cases=plan()
    choices={str(i):{key:list(v) for key,v in arms.items()}for i,row,arms,options in cases}
    course.register(OUT/"selection.json",choices)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),selection=digest(OUT/"selection.json"),
        bank=digest(BANK/"result.json"),first={k:digest(HERE/k/"result.json")for k in TRIALS},method=digest(HERE/"service_secondskills48.py"),commands=digest(HERE/"teacher_fork_probe.py"),
        source=digest(FOLDER/"train.json"),seed=SEED,arms=ARMS,
        design="Only 36 unsolved mandatory-detour native training parents from the full single-substitution study. Restrict first substitution to cases with remaining steps. Closest alternative at start, closest later, most distinct types visited, random, earliest actual turn after movement and latest substitution followed by a new service type relative to the original. Ties by score gap then step and action. Reuse shared initial choices. Try all seven different second actions at every subsequent view until first repeat since the first correction. Verify every win from the actual start and both disagreements with the reference. Incomplete first-choice search. No evaluation or parameter updates."))
    net=policy(actor,"cpu")
    counts=defaultdict(Counter)
    methods=defaultdict(Counter)
    shared=Counter()
    hashes={}
    wins={}
    for n,(i,row,arms,options) in enumerate(cases,1):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{i:04d}.json.gz"
        cache={}
        keys=sorted(set(arms.values()))
        if not path.exists():
            trials=[[j,c,collect(net,row,options[j,c],(j,c),cache)]for j,c in keys]
            obj=dict(task=row["task_id"],trials=trials)
            temp=path.with_suffix(".tmp")
            temp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            temp.replace(path)
        hashes[path.name]=digest(path)
        data=json.loads(gzip.decompress(path.read_bytes()))
        assert data["task"]==row["task_id"] and [(j,c)for j,c,_ in data["trials"]]==keys
        winners=[]
        successful=set()
        jobs=Counter(maps=1,first_choices=len(keys))
        for j,c,trials in data["trials"]:
            t=options[j,c]
            assert len(trials)>0 and len(trials)%7==0
            assert [[k,d]for k,d,p in trials]==[[k,d]for k in range(j+1,j+1+len(trials)//7)for d in range(8)if d!=int(t["commands"][k])]
            for k,d,p in trials:
                assert p["commands"].startswith(t["commands"][:k]+str(d)) and p["steps"]==len(p["commands"])
                assert p["name"]==t["name"]==row["name"] and p["success"]==(p["status"]=="SUCCESS")
                jobs.update(alternatives=1,commands=p["steps"],new_commands=p["steps"]-k,wins=p["success"])
                if p["success"]:
                    verify_win(net,row,p,j,k,cache)
                    successful.add((j,c))
                    winners.append(dict(task=row["task_id"],changes=[j,k],ride=p))
                else:assert p["actual_return"]==0.
        jobs.update(solved=int(bool(winners)))
        for key in ("total",row["family"]):counts[key].update(jobs)
        successes=[key for key,v in arms.items()if v in successful]
        shared["+".join(successes)or "none"]+=1
        for key in ARMS:
            methods[key].update(eligible=int(key in arms),won=int(key in successes),unique=int(successes==[key]))
        if winners:wins[str(i)]=max(winners,key=lambda w:(w["ride"]["actual_return"],-w["ride"]["steps"]))
        if n%3==0:print(n,dict(counts["total"]),flush=True)
    assert len(hashes)==counts["total"]["maps"]==36 and counts["total"]["solved"]==len(wins)
    course.register(OUT/"selected.json",wins)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,methods=methods,
        combinations=shared,selected=digest(OUT/"selected.json"),files=hashes))
    print(dict(counts["total"]),methods,flush=True)
if __name__=="__main__":main()
