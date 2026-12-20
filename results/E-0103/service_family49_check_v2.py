"""Проверка полных учебных поездок, порядка старта и охвата фазы 187 без запуска обучения."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import torch

from protocol import HERE,course,digest,read,SEED
from service_family49 import OUT,ARMS,METHODS,GROUPS,COLUMNS as COLS,STEPS,PARENTS,base,paired

def encode(o):
    return sha256(json.dumps(o,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def inspect(path,bank,pools,old,lesson,seed,reg):
    s=read(path/"summary.json")
    c=s["config"]
    m,g=c["method"],c["group"]
    assert c["seed"]==seed and c["learning_rate"]==reg["lr"]==.000025
    assert c["group"]in GROUPS and c["course"]==base.FRONT and c["origin"]=="family49-"+lesson
    assert c["family_bank"]==reg["native"] and c["achieved_bank"]==reg["achieved"] and c["frontier"]==reg["frontier"]
    assert s["initial_dev"]==49 and s["weights"]==digest(path/"weights.pt")
    assert c["source_weights"]==reg["weights"][lesson] and read(path/"config.json")["initial"]==c["source_weights"]
    new=torch.load(path/"weights.pt",map_location="cpu",weights_only=True)["state"]
    changed=0
    for k,W in old.items():
        assert torch.isfinite(new[k]).all()
        delta=new[k]!=W
        if k=="head.0.weight":
            changed=int(delta.sum())
            delta[:,COLS]=False
        assert not delta.any()
    dev=read(path/"dev/rides.json")
    stage=read(path/"stage/rides.json")
    assert len(dev)==len(stage)==100
    assert s["dev"]==sum(p["success"]for p in dev)
    assert s["stage"]==sum(p["qualified"]for p in stage)
    ctr=Counter()
    side=defaultdict(Counter)
    tasks=defaultdict(set)
    observed=defaultdict(set)
    lines=(path.parent/"groups.jsonl").read_bytes().splitlines()[:s["groups"]]
    schedule=base.NativeFamilySchedule(pools,seed)
    schedule.begin_block(c)
    order=[]
    first=[]
    updates=0
    assert len(lines)==s["groups"]
    for i,raw in enumerate(lines,1):
        p=json.loads(raw)
        task,kind=schedule.next()
        assert i==p["group"] and p["task"]==task and p["kind"]==kind and len(p["rides"])==g
        assert "train" in bank[task]["name"]
        order.append(task)
        if i<=2:first.append(encode(p["rides"]))
        wins=sum(t["success"]for t in p["rides"])
        if wins < g:
            schedule.weak.add(task)
        varying=len(set(t["actual_return"]for t in p["rides"]))>1
        accepted=(m!="dapo" or 0<wins<g)
        assert p["wins"]==wins and p["varying"]==varying and p["accepted"]==accepted
        assert p["updates"]>=updates and (accepted or p["updates"]==updates)
        run=Counter(groups=1,accepted=int(accepted),mixed=int(0<wins<g),varying=int(varying),empty=int(wins==0),all_won=int(wins==g),updates=p["updates"]-updates)
        updates=p["updates"]
        tasks[kind].add(task)
        if wins:observed[kind].add(task)
        for t in p["rides"]:
            assert len(t["commands"])==t["steps"] and t["reward"]=="log-linear-exp"
            assert (.85<=t["actual_return"]<=1.) if t["success"] else t["actual_return"]==0.
            env=course.CourseRide(bank[task])
            for j,u in enumerate(t["commands"]):
                assert u in "01234567" and env.step(int(u))[1]==(j+1==t["steps"])
            assert env.record()==t
            run.update(rides=1,wins=t["success"],commands=t["steps"],reward=t["actual_return"],
                       bumps=t["bumps"],refuels=t["refuels"],repairs=t["repairs"])
        ctr.update(run)
        side[kind].update(run)
        assert ctr["commands"]==p["commands"]
    assert ctr["commands"]==s["commands"] and ctr["updates"]==s["updates"]
    expected=read(path/"tape-audit.json")["train"]
    for field in ("rides","commands","groups","wins","accepted"):assert ctr[field]==expected[field]
    assert ctr["varying"]==expected["varied"] and ctr["empty"]==expected["zero_finish_groups"]
    for key,v in side.items():
        v["distinct"]=len(tasks[key])
        v["ever_won"]=len(observed[key])
    return dict(method=m,g=g,seed=seed,lesson=lesson,dev=s["dev"],stage=s["stage"],stage_finishes=sum(p["success"]for p in stage),
                weights=s["weights"],changed=changed,dev_tape=encode({p["name"]:p["commands"]for p in dev}),counts=ctr,
                by_kind=side,source=digest(path/"summary.json"),tape=sha256(b"\n".join(lines)).hexdigest(),first=first,order=order)

def main(budget,upto,final=False):
    torch.set_num_threads(1)
    assert budget in STEPS and upto in GROUPS
    reg=read(OUT/"registration.json")
    assert reg["driver"]==digest(HERE/"service_family49.py")
    assert reg["stable"]==digest(HERE/"llds_batched.py") and reg["common"]==digest(paired.OUT.parent/"service_family41.py")
    assert all(v==digest(HERE/k)for k,v in reg["code"].items())
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    assert list(COLS)==list(range(512,544)) and reg["columns"]==COLS
    pools,bank=paired.pools_and_rows()
    previous={k:torch.load(p/"weights.pt",map_location="cpu",weights_only=True)["state"]for k,p in PARENTS.items()}
    for k,path in PARENTS.items():
        assert reg["weights"][k]==digest(path/"weights.pt")==read(path/"dev-native-cpu-replay.json")["weights"]
    records=[(a,m,g,SEED)for g in GROUPS if g<=upto for a in ARMS for m in METHODS]
    if final:
        data=read(OUT/"complete.json")
        assert data["registration"]==digest(OUT/"registration.json") and upto==max(GROUPS)
        records.extend((p["arm"],p["method"],p["group"],p["seed"])for p in data["outcomes"]
                       if p["budget"]==budget and p["seed"]!=SEED)
        assert len(records)==sum(p["budget"]==budget for p in data["outcomes"])
    assert len(records)==len(set(records))
    pairs=defaultdict(list)
    details={}
    total=Counter()
    for a,m,g,seed in records:
        name=f"{m}-g{g}-family49-{a}-s{seed}-{base.FRONT}"
        folder=HERE/"runs"/name/str(budget)
        p=inspect(folder,bank,pools,previous[a],a,seed,reg)
        rec=read(OUT/"points"/f"{a}-{m}-g{g}-{seed}-{budget}.json")
        assert p["g"]==g and p["method"]==m and rec["seed"]==seed and rec["budget"]==budget
        assert all(p[k]==rec[k]for k in ("dev","stage","weights","changed"))
        assert all(p["counts"][k]==rec[k]for k in ("commands","updates","groups"))
        pairs[f"{a}-g{g}-s{seed}"].append(p)
        details[name]=p
        total.update(p["counts"])
    checks={}
    for key,subset in pairs.items():
        shortest=min(len(p["order"])for p in subset)
        assert all(p["order"][:shortest]==subset[0]["order"][:shortest]for p in subset)
        assert shortest>0 and len(set(p["first"][0]for p in subset))==1
        checks[key]=dict(shortest=shortest,identical_first_group=True,methods=[v["method"] for v in subset])
    record=dict(code=digest(Path(__file__)),registration=digest(OUT/"registration.json"),budget=budget,through_group=upto,
                paired=checks,totals=total,details=details,with_repeats=final,
                scope="Cumulative budget. Checked source, 32 columns of the hidden layer, all recorded training "
                "actions in the simulator, rejected groups, schedule, common prefix and first rides by source and seed. "
                "Dev and stage rides recounted from disk only.")
    file="retry-aware-"+("complete" if final else "primary")+f"-{budget}-g{upto}.json"
    if final and budget==1024:
        old=read(HERE/"family49-checked/complete-1024-g32.json")
        assert old["code"]==digest(HERE/"service_family49_check.py")
        for field in ("totals","details","paired"):
            assert old[field]==record[field]
        record["checked_previous"]=digest(HERE/"family49-checked/complete-1024-g32.json")
    course.register(HERE/"family49-checked"/file,record)
    print(len(details),dict(total),Counter(p["dev"]for p in details.values()),flush=True)
if __name__=="__main__":
    assert len(sys.argv)in (3,4) and (len(sys.argv)==3 or sys.argv[3]=="final")
    main(int(sys.argv[1]),int(sys.argv[2]),len(sys.argv)==4)
