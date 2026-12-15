"""Вторая замена действия после четырёх вариантов первой на дополнительных учебных картах."""
from collections import Counter,defaultdict
import copy
import gzip
import json
from pathlib import Path
import random
import torch

from protocol import HERE,digest,course,read,SEED
from service_postskills48 import source,verified,SOURCE,OUT as BANK
from service_leaf_training import policy
from teacher_fork_probe import choose_many

OUT=HERE/"secondskills48"
ARMS=("first","later","visit","sample")

def plan():
    rows,tapes=source()
    x,(a,b,r),_=verified()
    idx=x["index"]
    gap=x["q"].max(1,keepdim=True).values-x["q"]
    assert gap.shape==r.shape
    out=[]
    for i,(row,t) in enumerate(zip(rows,tapes,strict=True)):
        if not row["required"] or t["success"]:continue
        pos=idx==i
        if r[pos].any():continue
        local=gap[pos]
        tapes_i=json.loads(gzip.decompress((BANK/f"{i:04d}.json.gz").read_bytes()))
        assert tapes_i["task"]==row["task_id"]
        options={(j,c):p for j,c,p in tapes_i["records"] if p["steps"]>j+1}
        assert not any(p["success"]for p in options.values())
        def rank(k):return (float(local[k[0],k[1]]),*k)
        def site(k):
            p=options[k]
            return (-(int(p["refuels"]>0)+int(p["repairs"]>0)),*rank(k))
        chosen={}
        for name,keep in (("first",[k for k in options if k[0]==0]),("later",[k for k in options if k[0]>0])):
            if keep:chosen[name]=min(keep,key=rank)
        if options:
            chosen["visit"]=min(options,key=site)
            chosen["sample"]=random.Random(f"E103-secondskills48/{SEED}/{i}").choice(sorted(options))
        out.append((i,row,chosen,options))
    assert len(out)==507
    return out

def collect(net,row,tape,first,cache):
    j,c=first
    sim=course.CourseRide(row)
    states={}
    visits=[]
    seen=set()
    repeats=False
    for step,action in enumerate(tape["commands"]):
        v=sim.view()
        visits.append(v)
        if step>j and not repeats:
            if v in seen:repeats=True
            else:
                seen.add(v)
                for d in range(8):
                    if d==int(action):continue
                    other=copy.deepcopy(sim)
                    states[step,d]=(other,other.step(d)[1])
        assert sim.step(int(action))[1]==(step+1==tape["steps"])
    assert sim.record()==tape and int(tape["commands"][j])==c
    choose_many(net,visits,cache)
    assert [i for i,v in enumerate(visits)if cache[v]!=int(tape["commands"][i])]==[j]
    assert len(states)==7*len(seen)>0
    active=[ride for ride,done in states.values()if not done]
    while active:
        views=[ride.view()for ride in active]
        choose_many(net,views,cache)
        active=[ride for ride,v in zip(active,views,strict=True) if not ride.step(cache[v])[1]]
    return [[step,d,ride.record()]for (step,d),(ride,done)in states.items()]

def verify_win(net,row,ride,j,k,cache):
    sim=course.CourseRide(row)
    views=[]
    for n,c in enumerate(ride["commands"]):
        views.append(sim.view())
        assert sim.step(int(c))[1]==(n+1==ride["steps"])
    assert sim.record()==ride and ride["success"] and .85<=ride["actual_return"]<=1.
    choose_many(net,views,cache)
    assert [n for n,v in enumerate(views)if cache[v]!=int(ride["commands"][n])]==[j,k]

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
        bank=digest(BANK/"result.json"),first=digest(HERE/"service_postskills48.py"),commands=digest(HERE/"teacher_fork_probe.py"),
        source=digest(HERE/"service-skills-v1/train.json"),seed=SEED,arms=ARMS,
        design="Only 507 unsolved mandatory-service training parents from the full single-substitution study. Restrict first substitution to cases with remaining steps. Closest alternative at start, closest later, most distinct types visited and random. Ties by score gap then step and action. Reuse shared initial choices. Try all seven different second actions at every subsequent view until first repeat since the first correction. Verify every win from the actual start and both disagreements with the reference. Incomplete first-choice search. No evaluation or parameter updates."))
    net=policy(actor,"cpu")
    counts=defaultdict(Counter)
    methods=defaultdict(Counter)
    shared=Counter()
    hashes={}
    wins={}
    for n,(i,row,arms,options) in enumerate(cases):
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
        for key in ("total",row["family"],"depth"+str(row["band"])):counts[key].update(jobs)
        successes=[key for key,v in arms.items()if v in successful]
        shared["+".join(successes)or "none"]+=1
        for key in ARMS:
            methods[key].update(eligible=int(key in arms),won=int(key in successes),unique=int(successes==[key]))
        if winners:wins[str(i)]=max(winners,key=lambda w:(w["ride"]["actual_return"],-w["ride"]["steps"]))
        if n%25==0:print(n,dict(counts["total"]),flush=True)
    assert len(hashes)==counts["total"]["maps"]==507 and counts["total"]["solved"]==len(wins)
    course.register(OUT/"selected.json",wins)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,methods=methods,
        combinations=shared,selected=digest(OUT/"selected.json"),files=hashes))
    print(dict(counts["total"]),methods,flush=True)
if __name__=="__main__":main()
