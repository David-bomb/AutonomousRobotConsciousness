"""Самостоятельная проверка сохранённых решений и физики волн 4 и 1. Контроллер не вызывается."""
import argparse
from collections import Counter, deque
import gzip
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys
import time
import zipfile

HERE=Path(__file__).resolve().parent
DIP=Path("C:/Users/David/University/Diplom")
RUN=DIP/"results/RL90-2steps"
sys.path.insert(0,str(RUN/"verify"))
from audit import check, load_banks

SEALS={1:"741dd3ac0e470a842161d3acf89e8bf479bee494417aa8b5e677a8cbaab7e411",
       4:"51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3"}
STEPS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
FIELDS="step x y fuel health dF dR memory_sha256 window scores action moved next_x next_y next_fuel next_health outcome".split()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def file_hash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(p,o):
    data=json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if p.exists():
        check(p.read_bytes()==data,p)
    else:
        with p.open("xb") as f:
            f.write(data)


class Board:
    def __init__(self,row):
        self.row=row
        grid=row["grid"]
        self.width=w=len(grid[0])
        self.height=h=len(grid)
        flat="".join(grid)
        self.start,self.goal=flat.index("A"),flat.index("B")
        self.tiles=flat.replace("A",".")
        self.points={c:[i for i,t in enumerate(flat) if c==t] for c in "FR"}
        self.table={}
        self.windows={}
        self.around={}
        def road(xx,yy):
            return 0<=xx<w and 0<=yy<h and grid[yy][xx]!="#"
        for pos,c in enumerate(flat):
            if c=="#":
                continue
            y,x=divmod(pos,w)
            self.table[pos]=tuple(pos+dx+dy*w if road(x+dx,y+dy) and (dx==0 or dy==0 or
                road(x,y+dy) and road(x+dx,y)) else pos for dx,dy in STEPS)
            self.windows[pos]=["".join(self.tiles[j*w+i] if 0<=i<w and 0<=j<h else "#" for i in range(x-1,x+2))
                               for j in range(y-1,y+2)]
            self.around[pos]=tuple(j*w+i for j in range(max(0,y-1),min(h,y+2)) for i in range(max(0,x-1),min(w,x+2)))
        self.lengths={}
        for c,points in self.points.items():
            field={p:0 for p in points}
            queue=deque(points)
            while queue:
                p=queue.popleft()
                for q in self.table[p]:
                    if q not in field:
                        field[q]=field[p]+1
                        queue.append(q)
            self.lengths[c]=field


class Trip:
    def __init__(self,b):
        self.b=b
        self.p=b.start
        self.f,self.h=b.row["fuel"],b.row["health"]
        self.n=0
        self.status="RUNNING"
        self.services=Counter()
        self.first={}
        self.observed=set()
        self.memory=bytearray(ord(c) if c in "FR" else 63 for c in b.tiles)
        self.memory_hash=""
        self.both=None

    def snapshot(self):
        b=self.b
        if self.p not in self.observed:
            self.observed.add(self.p)
            for i in b.around[self.p]:
                self.memory[i]=ord(b.tiles[i])
            w=b.width
            self.memory_hash=sha(b"\n".join(self.memory[i:i+w] for i in range(0,len(self.memory),w)))
            if self.both is None and all(any(len(b.around[p])==9 and all(self.memory[i]!=63 for i in b.around[p])
                    for p in b.points[c]) for c in "FR"):
                self.both=self.n
        y,x=divmod(self.p,b.width)
        return [self.n+1,x,y,self.f,self.h,b.lengths["F"].get(self.p),b.lengths["R"].get(self.p),
                self.memory_hash,b.windows[self.p]]

    def step(self,a):
        check(self.status=="RUNNING" and type(a) is int and 0<=a<8,("invalid transition",self.n,a))
        b=self.b
        target=b.table[self.p][a]
        moved=target!=self.p
        self.p=target
        self.n+=1
        self.f-=1
        self.h-=1-self.n%2
        service=b.tiles[target]
        if moved and service in "FR":
            self.services[service]+=1
            self.first.setdefault(service,self.n)
            if service=="F":
                self.f=100
            else:
                self.h=100
        if target==b.goal:
            self.status="SUCCESS"
        elif self.f==0:
            self.status="EMPTY"
        elif self.h==0:
            self.status="BROKEN"
        elif self.n>=8*b.width*b.height:
            self.status="LIMIT"
        y,x=divmod(self.p,b.width)
        return [moved,x,y,self.f,self.h,self.status]

    def verdict(self):
        check(self.status!="RUNNING","unfinished trip")
        y,x=divmod(self.p,self.b.width)
        return dict(outcome=self.status,steps=self.n,refuels=self.services["F"],repairs=self.services["R"],
                    final_position=[x,y],final=[self.f,self.h])


def trace(board,directory,split,seal):
    row=board.row
    path=directory/split/(row["name"]+".jsonl.gz")
    trip=Trip(board)
    actions=bytearray()
    with gzip.open(path,"rb") as f:
        header=json.loads(next(f))
        check((header["id"],header["tier"],header["split"],header["geometry"],header["seal_sha256"],
            header["initial"],header["fields"])==(row["name"],row["tier"],split,row["geometry"],seal,
                                                 [row["fuel"],row["health"]],FIELDS),path)
        for raw in f:
            record=json.loads(raw)
            if isinstance(record,dict):
                check(record["final"]==trip.verdict() and record["actions_sha256"]==sha(actions),path)
                trip.snapshot()
                check(record["labels"]==dict(first_refuel=trip.first.get("F"),first_repair=trip.first.get("R"),
                    first_both_windows=trip.both,unique_positions=len(trip.observed),
                    stage="before_both_windows" if trip.both is None else "after_both_windows"),path)
                check(not f.read(1),path)
                header.pop("fields")
                return {**header,**record}
            check(record[:9]==trip.snapshot(),(path,trip.n,"perception"))
            values,a=record[9:11]
            check(len(values)==8 and any(s is not None for s in values),(path,trip.n,"score vector"))
            check(all(s is None or type(s) in (int,float) and math.isfinite(s) for s in values),(path,trip.n,"score"))
            winner=max(range(8),key=lambda j:float("-inf") if values[j] is None else values[j])
            check(winner==a,(path,trip.n,"action"))
            transition=trip.step(a)
            check(record[11:]==transition,(path,trip.n,"transition"))
            actions.append(a)
    raise RuntimeError(f"Оборванный журнал {path}")


def source_archive():
    target=HERE/"development-sources.zip"
    if not target.is_file():
        src=HERE.parent/"fuelreturn"
        with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED) as z:
            for key in ["dev","A","B"]:
                name="reported-"+key+".jsonl"
                info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED
                z.writestr(info,(src/name).read_bytes())
    return target


def candidate():
    directory=RUN/"wave4"
    sealfile=directory/"seal.json"
    check(file_hash(sealfile)==SEALS[4],sealfile)
    seal=read(sealfile)
    for path,expected in seal["files"].items():
        check(file_hash(directory/path)==expected,path)
    ctrl=read(RUN/"wave4-control"/"conditions.json")
    check(ctrl["seal_sha256"]==SEALS[4] and ctrl["protocol"]==dict(health_period=2,
        threshold_per_original_bank=90,tries=1,move_order="NORTH EAST SOUTH WEST NE SE SW NW".split()),"control protocol")
    for name,digest in ctrl["evaluator"].items():
        check(file_hash(RUN/"verify"/name)==digest,name)
    for name,digest in ctrl["physics"].items():
        check(file_hash(DIP/name)==digest,name)
    banks,inventory=load_banks([((directory/p).resolve(),v) for p,v in seal["extra_train"].items()])
    check(inventory==ctrl["geometry_audit"],"geometry audit")
    return seal,banks


def selected(banks):
    fuel=RUN/"fuelreturn"
    decision=read(RUN/"wave4-decision.json")
    plan=read(RUN/"wave4-plan.json")
    check(file_hash(fuel/"freeze.json")==plan["freeze_sha256"]==decision["freeze"],"training freeze")
    check(file_hash(RUN/"wave4-plan.json")==decision["plan"] and decision["promoted"],"promotion plan")
    weights=read(fuel/"weights.json")
    check(file_hash(fuel/"weights.json")==plan["weights_sha256"],"weight fingerprint")
    check(read(fuel/"reported-configs.json")["candidates"][3]==read(fuel/"freeze.json")["weights"]==weights["weights"],"selected weights")
    by_split={"dev":banks["dev"]}
    large=DIP/"results/E-0016/sequence/spatial/large.jsonl"
    with large.open("rb") as f:
        rows=[json.loads(s) for s in islice(f,9000,9400)]
    for i,s in enumerate("ABCD"):
        by_split[s]=rows[100*i:100*(i+1)]
    total={}
    dev_actions={}
    saved={}
    steps=0
    with zipfile.ZipFile(source_archive()) as z:
        for split,maps in by_split.items():
            reported=split in ("dev","A","B")
            raw=z.read("reported-"+split+".jsonl") if reported else (RUN/"wave4-training"/(split+".jsonl")).read_bytes()
            saved[split]=sha(raw)
            all_rows=[json.loads(line) for line in raw.splitlines()]
            keyed={r["geometry"]:r for r in all_rows}
            check(len(keyed)==len(all_rows)==len(maps)==100,split)
            wins=0
            for row in maps:
                entry=keyed[row["geometry"]]
                r=entry["results"][3] if reported else entry
                if reported:
                    check(r["index"]==3 and entry["name"]==row["name"],row["name"])
                seq=bytes(map(int,r["actions"])) if reported else bytes.fromhex(r["actions"])
                trip=Trip(Board(row))
                for a in seq:
                    trip.step(a)
                physical=trip.verdict()
                check(all(r[key]==physical[key] for key in ("outcome","steps","refuels","repairs")),(row["name"],split))
                if reported:
                    check(r["xy"]==physical["final_position"] and r["stocks"]==physical["final"],row["name"])
                if split=="dev":
                    dev_actions[row["geometry"]]=sha(seq)
                steps+=len(seq)
                wins+=physical["outcome"]=="SUCCESS"
            total[split]=wins
    check(total==decision["totals"] and total["dev"]>=85 and total["A"]+total["B"]>=160 and total["C"]+total["D"]>163,"selection totals")
    return dict(records=500,steps=steps,success=total,sources_sha256=saved,plan_sha256=decision["plan"],
                freeze_sha256=decision["freeze"],decision_sha256=file_hash(RUN/"wave4-decision.json"),
                development_archive_sha256=file_hash(source_archive())),dev_actions


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight",action="store_true")
    ap.add_argument("--follow",action="store_true",help="Дождаться публикации завершённых журналов текущей серии.")
    args=ap.parse_args()
    seal,banks=candidate()
    pre,dev=selected(banks)
    pre["files_sealed"]=len(seal["files"])
    write(HERE/"selection-check.json",pre)
    print(pre["success"],flush=True)
    if args.preflight:
        return
    sessions={wave:RUN/f"wave{wave}-control" for wave in SEALS}
    canonical={wave:[] for wave in SEALS}
    comparisons=[]
    for split,rows in banks.items():
        for w,directory in sessions.items():
            expected={r["name"]+".jsonl.gz" for r in rows}
            if args.follow:
                while not all((directory/split/n).is_file() for n in expected):
                    time.sleep(5)
            check({p.name for p in (directory/split).glob("*.jsonl.gz")}==expected,(directory,split))
        for row in rows:
            board=Board(row)
            pair={}
            for w,directory in sessions.items():
                item=trace(board,directory,split,SEALS[w])
                canonical[w].append(item)
                pair["wave"+str(w)]=dict(status=item["final"]["outcome"],actions=item["actions_sha256"],steps=item["final"]["steps"])
            if split=="dev":
                check(pair["wave4"]["actions"]==dev[row["geometry"]],row["name"])
            comparisons.append(dict(split=split,id=row["name"],geometry=row["geometry"],tier=row["tier"],**pair))
        print(split,"проверено",flush=True)
    paired={}
    totals={}
    for w,arr in canonical.items():
        if args.follow:
            while not (sessions[w]/"summary.json").is_file():
                time.sleep(5)
        summary=read(sessions[w]/"summary.json")
        check(summary["seal_sha256"]==SEALS[w] and arr==read(sessions[w]/"episodes.json"),(w,"archived episodes"))
        check(sha(json.dumps(arr,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())==summary["episodes_sha256"],(w,"episodes fingerprint"))
        totals[w]=dict(steps=0,episodes=len(arr),wins={})
        for split in banks:
            batch=[r for r in arr if r["split"]==split]
            counts=dict(Counter(r["final"]["outcome"] for r in batch))
            steps=sum(r["final"]["steps"] for r in batch)
            check(dict(total=len(batch),success=counts.get("SUCCESS",0),outcomes=counts,steps=steps)==summary["banks"][split],(w,split))
            totals[w]["steps"]+=steps
            totals[w]["wins"][split]=counts["SUCCESS"]
        check(summary["pass_all"]==all(totals[w]["wins"][s]>=90 for s in ("I","II","III")),(w,"threshold"))
    for split in banks:
        batch=[r for r in comparisons if r["split"]==split]
        cross=Counter((r["wave1"]["status"]=="SUCCESS",r["wave4"]["status"]=="SUCCESS") for r in batch)
        paired[split]=dict(both=cross[True,True],neither=cross[False,False],rescued=cross[False,True],lost=cross[True,False],
                           unchanged_actions=sum(r["wave1"]["actions"]==r["wave4"]["actions"] for r in batch))
    write(HERE/"pairs.json",comparisons)
    report=dict(seals=SEALS,totals=totals,paired=paired,dev_same_as_preselection=100,
                selection_check_sha256=file_hash(HERE/"selection-check.json"),pairs_sha256=file_hash(HERE/"pairs.json"))
    write(HERE/"receipt.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    main()
