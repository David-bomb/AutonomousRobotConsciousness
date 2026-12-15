"""Посчитать видимость сервисов по архиву dev. Без модели, среды, поиска маршрутов и новых поездок."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXP = OUT.parent
PRE = EXP/"dev-top5-20261215"
DEV = EXP.parent/"E-0018/data/dev.jsonl"
SEL = "37850df97e0ffd6d272aa9ac9f2211761589ff96f4a9742b93f685ea5c9b6b4e"
ARCH = "e6486f846a7744ac759fcdd4c95a98b8cce0bac67273182aa31e9b0adeb652d2"
MOVES = {"NORTH":(0,-1),"EAST":(1,0),"SOUTH":(0,1),"WEST":(-1,0),
         "NE":(1,-1),"SE":(1,1),"SW":(-1,1),"NW":(-1,-1)}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, ref):
    raw=path.read_bytes()
    check(sha256(raw).hexdigest()==ref,path.name)
    return json.loads(raw)


def save(path, raw):
    if path.exists():
        check(path.read_bytes()==raw, "changed record")
    else:
        with path.open("xb") as f:
            f.write(raw)


def annotate(row, desc, tape, details, tag):
    grid=row["grid"]
    w,h=len(grid[0]),len(grid)
    def cell(x,y):
        return grid[y][x] if 0<=x<w and 0<=y<h else "#"

    # Для диагонали открыты обе боковые клетки. Удар не переносит на сервис.
    def free(x,y,dx,dy):
        return all(cell(i,j)!="#" for i,j in [(x+dx,y+dy),(x+dx,y),(x,y+dy)])

    x,y=next((x,y) for y,s in enumerate(grid) for x,v in enumerate(s) if v=="A")
    need="".join(k for k,lim in [("F",row["fuel"]),("R",2*row["health"])] if desc["feasible"]>lim)
    check(bool(need)==(desc["kind"] in ("on_path","detour")),"required")
    check(all(any(k in s for s in grid) for k in need),"known sites")
    seen, enterable, service = {}, {}, {}
    visits=Counter()
    bumps=0
    for i,command in enumerate(tape["commands"],1):
        for dx,dy in MOVES.values():
            k=cell(x+dx,y+dy)
            if k in "FR":
                seen.setdefault(k,i)
                if free(x,y,dx,dy):
                    enterable.setdefault(k,i)
        dx,dy=tuple(MOVES.values())[int(command)]
        if free(x,y,dx,dy):
            x,y=x+dx,y+dy
            k=cell(x,y)
            if k in "FR":
                visits[k]+=1
                service.setdefault(k,i)
        else:
            bumps+=1
    check((visits["F"],visits["R"],bumps)==(tape["refuels"],tape["repairs"],tape["bumps"]),"service counts")
    check(service==details["first_service"] and visits==details["visits"] and
          [x,y]==details["end"] and bumps==details["bumps"], "trace agreement")
    check(tape["status"]==details["status"] and len(tape["commands"])==tape["steps"]==details["steps"],"status")
    check(all(seen[k]<=enterable[k]<=service[k] for k in service),"visibility order")
    missing="".join(k for k in need if k not in service)
    visible=any(k in seen for k in missing)
    adjacent=any(k in enterable for k in missing)
    ok=tape["status"]=="SUCCESS"
    check(not ok or not missing, "success without required type")
    if ok:
        label="success"
    elif not need:
        label="optional_failure"
    elif not missing:
        label="D"
    elif service:
        label="C"
    elif visible:
        label="B"
    else:
        label="A"
    group="all_five" if desc["wins"]==5 else ("no_winner" if not desc["wins"] else "mixed")
    loop=details["loop"]
    return dict(name=row["name"],model=tag,group=group,kind=desc["kind"],required=need,missing=missing,
                result=tape["status"],label=label,steps=tape["steps"],first_local=seen,first_legal=enterable,
                first_service=service,missing_seen=visible,missing_legal=adjacent,loop=bool(loop),
                loop_after_required=bool(label=="D" and loop and max(service[k] for k in need)<=loop["prefix"]+loop["period"]))


def summarize(rows):
    failures=[x for x in rows if x["label"] in ("A","B","C","D")]
    c=[x for x in failures if x["label"]=="C"]
    d=[x for x in failures if x["label"]=="D"]
    missing=[(x,k) for x in failures for k in x["missing"]]
    return dict(maps=len({x["name"] for x in rows}),rides=len(rows),wins=sum(x["result"]=="SUCCESS" for x in rows),
                failures=len(failures),labels={k:sum(x["label"]==k for x in failures) for k in "ABCD"},
                loops={k:sum(x["loop"] and x["label"]==k for x in failures) for k in "ABCD"},
                b_legal=sum(x["label"]=="B" and x["missing_legal"] for x in failures),
                c_other_only=sum(len(x["required"])==1 for x in c),c_partial=sum(len(x["required"])==2 for x in c),
                c_missing_seen=sum(x["missing_seen"]for x in c),c_missing_legal=sum(x["missing_legal"]for x in c),
                d_status=dict(Counter(x["result"]for x in d)),d_loop_after_required=sum(x["loop_after_required"]for x in d),
                by_missing_type={k:dict(Counter("can_enter" if k in x["first_legal"] else
                      "seen_blocked" if k in x["first_local"] else "not_local" for x,t in missing if k==t))for k in "FR"})

def main():
    selection=read(PRE/"selection.json",SEL)
    dev=read(PRE/"dev-errors.json",ARCH)
    data=DEV.read_bytes()
    check(sha256(data).hexdigest()==selection["dev"]==dev["bank"] and dev["selection"]==SEL,"dev seal")
    check(list(MOVES)==selection["protocol"]["actions"],"move order")
    bank={z["name"]:z for z in map(json.loads,data.splitlines())}
    check(bank.keys()==dev["maps"].keys() and len(bank)==100,"dev bank")
    records=[]
    for z in selection["checkpoints"]:
        tag=z["id"]
        folder=(EXP/z["point"]).resolve()
        check(folder.is_relative_to(EXP/"runs"),"scope")
        saved=read(folder/"dev/rides.json",z["tape"])
        tapes={t["name"]:t for t in saved}
        details={t["name"]:t for t in dev["details"][tag]}
        check(bank.keys()==tapes.keys()==details.keys() and len(saved)==100,"ids")
        for name,row in bank.items():
            records.append(annotate(row,dev["maps"][name],tapes[name],details[name],tag))
    check(len(records)==500,"selection size")
    required=[x for x in records if x["required"]]
    groups={}
    for group in ("all","no_winner","mixed","all_five"):
        rows=[z for z in required if group=="all" or z["group"]==group]
        by_map={k:[x for x in rows if x["name"]==k]for k in sorted({z["name"]for z in rows})}
        check(all(len(v)==5 and sum(z["result"]=="SUCCESS" for z in v)==dev["maps"][k]["wins"] for k,v in by_map.items()),"overlap")
        labels=Counter("".join(sorted({x["label"] for x in v if x["label"]!="success"})) or "success" for v in by_map.values())
        groups[group]=dict(total=summarize(rows),labels_per_map=dict(labels),
            by_kind={k:summarize([x for x in rows if x["kind"]==k])for k in ("on_path","detour")},
            by_model={m:summarize([x for x in rows if x["model"]==m])for m in dev["summaries"]})
        print(group,groups[group]["total"],"maps",dict(labels))
    text=StringIO(newline="")
    writer=csv.writer(text,delimiter=";")
    writer.writerow(["Карта dev","Модель","Группа","Условие","Необходимо","Пропущено","Конец","Класс","Ходов","Цикл",
                     "Окно F","Въезд возможен F","Въезд F","Окно R","Въезд возможен R","Въезд R"])
    for z in required:
        writer.writerow([z[k] for k in ("name","model","group","kind","required","missing","result","label","steps","loop")]+
                        [z[k].get(t,"") for t in "FR" for k in ("first_local","first_legal","first_service")])
    save(OUT/"required-dev.csv",text.getvalue().encode("utf-8-sig"))
    result=dict(selection=SEL,archive=ARCH,dev=selection["dev"],source=digest(Path(__file__)),
                csv=digest(OUT/"required-dev.csv"),checked=len(records),groups=groups,required=required)
    save(OUT/"breakdown.json",(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
