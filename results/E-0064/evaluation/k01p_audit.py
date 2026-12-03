"""Audit all K01p rows, all overlap checks, scheduled shards, release pins and duration."""
from collections import Counter,defaultdict,deque
from pathlib import Path
import math,json,hashlib,sys
src=Path("C:/Users/David/University/Diplom/results/E-0064")
ar=src/"runs";kd=ar/"K01p"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def save(p,obj):
    with p.open("x",encoding="utf-8") as file:json.dump(obj,file,indent=2)
rel=load(src/"data-release.json")
bankdir=src.parent/"E-0020/train-t02"
for key,digest in rel["release_files"].items():assert sha(bankdir/key)==digest
admit=load(bankdir/"admitted-train.json")
assert rel["study"]=="E-0064" and rel["bank"]==admit["id"]=="E-0020/T02"
bank=bankdir/"train.jsonl"
assert sha(bank)==rel["train_sha256"]==admit["sha256"]
data=rows(bank); assert len(data)==len({r["name"] for r in data})==12000
by=defaultdict(list)
for i,r in enumerate(data):
    by[r["family"]].append(i)
sorted_lists=[sorted(v,key=lambda i:hashlib.sha256(("64001/"+data[i]["name"]).encode()).digest()) for f,v in sorted(by.items())]
s=load(ar/"K-LOCK/split.json")
assert sha(ar/"K-LOCK/split.json")==load(ar/"K-LOCK/result.json")["sha"]
def part(lo,hi):return [i for g in sorted_lists for i in g[lo:hi]]
assert s["held"]==part(0,20) and s["tune"]==part(20,30) and s["rl"]==part(190,1200)
assert s["fit"]==[g[30:190] for g in sorted_lists] and s["pilot"]==part(30,32) and s["crosscheck"]==part(30,31)
assert load(kd/"indices.json")==s["pilot"]
rest=part(32,70)+s["tune"]+s["held"]
shards=[rest[::2],rest[1::2]]
assert len(set(s["pilot"]+rest))==700 and len(shards[0])==len(shards[1])==340 and set(shards[0]).isdisjoint(shards[1])
sys.path.insert(0,str(Path(__file__).resolve().parents[5]/"blind-navigation-causal/work/review/attempt-1"))
# Standard controls in the actual persisted K01p records.
fields=set("name family moves steps status success refuels repairs reward program switch_at".split())
from_start=rows(kd/"from-start.jsonl")
pairs={(r["name"],r["program"]):r for r in from_start}
assert len(pairs)==len(from_start)==160
records=rows(kd/"maps.jsonl")
assert [r["index"] for r in records]==s["pilot"]
off=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def decode(row,moves):
    g=tuple(x.replace("A",".") for x in row["grid"]);h,w=len(g),len(g[0])
    x,y=next((x,y) for y,t in enumerate(row["grid"]) for x,c in enumerate(t) if c=="A")
    gx,gy=next((x,y) for y,t in enumerate(g) for x,c in enumerate(t) if c=="B")
    mem=[[c if c in "FR" else "?" for c in r] for r in g]
    stations=[(x,y) for y,r in enumerate(g) for x,c in enumerate(r) if c in "FR"]
    fuel,health=row["fuel"],row["health"];refuels=repairs=0;first=[None]*3;last=(False,)*3;term=None
    for t,ch in enumerate(moves):
        assert term is None
        for b in range(max(y-1,0),min(y+2,h)):
            for a in range(max(x-1,0),min(x+2,w)):mem[b][a]=g[b][a]
        enough=sum(c in "#.B" for r in mem for c in r)>=2*math.ceil(math.sqrt(h*w))
        visit=any(all(mem[b][a]!="?" for a in range(max(i-1,0),min(i+2,w)) for b in range(max(j-1,0),min(j+2,h))) for i,j in stations)
        todo=[(x,y)];seen={(x,y)}
        while todo:
            i,j=todo.pop()
            if (i,j)==(gx,gy):break
            for dx,dy in off[:4]:
                a,b=i+dx,j+dy
                if 0<=a<w and 0<=b<h and (a,b) not in seen and ((a,b)==(gx,gy) or mem[b][a] in ".BFR"):
                    seen.add((a,b));todo.append((a,b))
        bits=(enough,visit,(gx,gy) in seen)
        assert all(not old or cur for old,cur in zip(last,bits))
        for i,cur in enumerate(bits):
            if cur and first[i] is None:first[i]=t
        last=bits
        dx,dy=off[int(ch)];a,b=x+dx,y+dy;fuel-=1;health-=int((t+1)%2==0)
        if 0<=a<w and 0<=b<h and "#" not in (g[b][a],g[b][x],g[y][a]):
            x,y=a,b
            if g[y][x]=="F":refuels+=1;fuel=100
            elif g[y][x]=="R":repairs+=1;health=100
        term="SUCCESS" if (x,y)==(gx,gy) else "EMPTY" if fuel==0 else "BROKEN" if health==0 else "LIMIT" if t+1==8*h*w else None
    assert term is not None
    return term,refuels,repairs,first
compared=0;total=paired_steps=0;field_counts=Counter()
for record in records:
    i=record["index"];case=data[i];assert (record["name"],record["family"])==(case["name"],case["family"])
    assert [r["program"] for r in record["programs"]]==list(range(16))
    for j,r in enumerate(record["programs"]):
        assert r.keys()==fields and r["name"]==case["name"] and r["family"]==case["family"] and r["steps"]==len(r["moves"])
        term,rf,rp,first=decode(case,r["moves"])
        assert (r["status"],r["refuels"],r["repairs"])==(term,rf,rp)
        assert r["success"]==int(term=="SUCCESS") and r["reward"]==r["success"]-.0005*min(r["steps"],200)
        assert r["switch_at"]==(None if j<4 else first[(j-4)%3])
        total+=r["steps"]
        if i in s["crosscheck"]:
            assert r==pairs[(r["name"],j)];compared+=1;paired_steps+=r["steps"];field_counts.update(r.keys())
assert compared==160 and all(v==160 for v in field_counts.values())
secs=load(kd/"result.json")["seconds"];budget=load(kd/"budget.json");assert budget["elapsed"]==secs and budget["fit"]==0
dur={size:(size+280)*1.4*secs/20/2 for size in (400,800,1600)}
assert min(dur.values())>2400 and dur[400]<=4500
dest=src/"evaluation/k01p-audit.json"
save(dest,dict(pilot=20,complete=320,from_start=160,all_fields=field_counts,all_commands=total,paired_commands=paired_steps,
    seconds=secs,prediction=dur,added_slots=len(rest),shards=[len(s) for s in shards],headroom=4500-dur[400],
    hashes={p.name:sha(p) for p in (src/"data-release.json",ar/"K-LOCK/split.json",kd/"from-start.jsonl",kd/"maps.jsonl",kd/"result.json",kd/"budget.json",src/"collect.py",Path(__file__))}))
print(compared,total,paired_steps,dur,len(rest))
