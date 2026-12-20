"""Вне обучения. Обязательность эффекта сервиса и проезда по его клетке на 62 картах."""
from collections import Counter,defaultdict,deque
from pathlib import Path
import inspect
import torch

from protocol import HERE,digest,course,read
from service_fullfail48 import verified,OUT as DATA,FOLDER
from service_secondnative48 import OUT as TWICE
from service_post49 import source,PARENTS
from service_post48 import rows_of
from service_sequence49 import OUT as SEQ
from maze.grid import destination
from policy_impl import MOVES

OUT=HERE/"required62"

def avoid(env,kind):
    # Disallow landing on one type. Keep the same grid at the corners of diagonal moves.
    level=env.level
    q=deque([(level.start,level.fuel,level.health,0)])
    seen=defaultdict(list)
    moves={}
    while q:
        pos,f,h,n=q.popleft()
        if pos==level.goal:return n
        if n>=env.limit or f<=0 or h<=0:continue
        frontier=seen[pos,n%env.health_period]
        if any(f<=u and h<=v for u,v in frontier):continue
        frontier.append((f,h))
        if pos not in moves:
            goals={destination(level.grid,pos,m)for m in MOVES}
            moves[pos]=[(p if p is not None else pos,level.grid[p[1]][p[0]] if p is not None else ".")for p in goals]
        for dest,tile in moves[pos]:
            if tile in kind:continue
            u=100 if tile=="F" else f-1
            v=100 if tile=="R" else h-int((n+1)%env.health_period==0)
            q.append((dest,u,v,n+1))
    return None

def measure(row):
    ref=course.CourseRide(row)
    assert ref.shortest==row["feasible_length"]>row["shortest"]
    cost={}
    for s in ("F","R","FR"):
        grid=[line.translate(str.maketrans(s,"."*len(s))) for line in row["grid"]]
        disabled=course.CourseRide(dict(row,grid=grid)).shortest
        skipped=avoid(ref.env,s)
        assert disabled is None or ref.shortest<=disabled
        assert skipped is None or disabled is not None and skipped>=disabled
        cost[s]=dict(disabled=disabled,skipped=skipped)
    assert cost["FR"]==dict(disabled=None,skipped=None)
    return cost

def main():
    torch.set_num_threads(1)
    x,(a,b,v)=verified()
    rows,_,tapes,_=rows_of(0)
    seq={t:source(t)[1]for t in PARENTS}
    assert read(TWICE/"result.json")["selected"]==digest(TWICE/"selected.json")
    two={int(k):p for k,p in read(TWICE/"selected.json").items()}
    assert len(two)==7
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
        baseline=digest(DATA/"result.json"),paired=digest(TWICE/"result.json"),sequence=digest(SEQ/"result.json"),
        physical=digest(Path(inspect.getfile(inspect.unwrap(course.shortest_finish)))),variants={k:digest(d/"weights.pt")for k,d in PARENTS.items()},
        design="Retrospective native training data only. Shortest feasible length with each service effect disabled compared with breadth-first search forbidding visits while preserving diagonal clearance. No labels or paths from this diagnostic used for training or action selection."))
    details=[]
    counts=defaultdict(Counter)
    for i,(row,ride)in enumerate(zip(rows,tapes,strict=True)):
        if row["feasible_length"]==row["shortest"]:continue
        flag=measure(row)
        need="".join(k for k in "FR"if flag[k]["disabled"]is None) or "either"
        visit="".join(k for k in "FR"if flag[k]["skipped"]is None) or "either"
        sep="zero"if ride["success"]else "one" if v[x["index"]==i].any()else "two" if i in two else "open"
        variants={k:int(r[i]["success"])for k,r in seq.items()}
        for k,r in seq.items():
            assert r[i]["name"]==row["name"]
        if sep=="two":
            trip=two[i]["ride"]
            assert trip["name"]==row["name"]and trip["success"]and min(trip["refuels"],trip["repairs"])>=1
            assert two[i]["task"]==row["task_id"]
        details.append(dict(index=i,id=row["task_id"],reference=sep,need=need,visit=visit,
            results=flag,length=row["feasible_length"],geometric=row["shortest"],observed=variants))
        for band in ("all",sep,"need-"+need,"visit-"+visit):
            counts[band].update(dict(maps=1,**variants))
            counts[band].update({"effect_"+need:1,"entry_"+visit:1,"ref_"+sep:1})
    assert [counts[k]["maps"]for k in ("all","zero","one","two","open")]==[62,9,17,7,29]
    course.register(OUT/"parents.json",details)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),records=digest(OUT/"parents.json"),
        counts=counts,scope="62 native detours of 960 train. Two means a known pair with no solution by one change before repeat. Open cases have incomplete first-choice coverage with two changes."))
    for key in ("all","zero","one","two","open"):print(key,dict(counts[key]))

if __name__=="__main__":main()
