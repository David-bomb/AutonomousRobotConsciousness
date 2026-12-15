"""Independently replay all training interventions with a separate board and step implementation."""
from collections import Counter,deque
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
LAB=next(p for p in (HERE.parents[1]/"diplom-rl90",HERE.parents[1]) if (p/"verify-wave4/review.py").is_file())
sys.path.insert(0,str(LAB/"verify-wave4"))
from review import Board,Trip

ROOT=next((p for p in HERE.parents if (p/"maze/environment.py").exists()),Path("C:/Users/David/University/Diplom"))


def distances(board,point):
    queue=deque([point])
    d={point:0}
    while queue:
        p=queue.popleft()
        for q in board.table[p]:
            if q not in d:
                d[q]=1+d[p]
                queue.append(q)
    return d


def verify(row,record):
    board=Board(row)
    first=record["first_type"]
    second="R" if first=="F" else "F"
    first_sites=board.points[first]
    second_sites=board.points[second]
    start=distances(board,board.start)
    goal=distances(board,board.goal)
    ds={x:distances(board,x) for x in [*first_sites,*second_sites]}
    direct=start[board.goal]
    small,big=sorted((row["fuel"],row["health"]))
    pairs=set()
    for x in first_sites:
        for y in second_sites:
            f,leg=start[x],ds[x][y]
            if not (f+row["first_witness_margin"]==small and f+leg+row["second_witness_margin"]==big):continue
            if not (4<=f<=min(27,direct//2) and f+goal[x]>=direct+2 and 4<=leg<=43 and big<min(direct,100)):continue
            if goal[y]>93 or goal[y]+leg>99:continue
            if all(start[z]>=4 and start[z]+goal[z]>direct for z in ds if z not in (x,y)):pairs.add((x,y))
    def addr(pt):return pt[1]*board.width+pt[0]
    assert pairs=={(addr(x),addr(y)) for x,y in record["pairs"]}
    p,q=map(addr,record["pairs"][0])
    fuel=p if first=="F" else q
    other,=set(board.points["F"])-{fuel}
    steps=0
    for mode,run in record["runs"].items():
        trip=Trip(board)
        phase=0
        for a in bytes.fromhex(run["actions"]):
            forced=phase<2 if mode=="witnessChain" else mode!="base" and not sum(trip.services.values())
            old=trip.p
            trip.step(a)
            if forced:
                sites={"witnessChain":(p if phase==0 else q,),"nearestF":board.points["F"],
                       "nearestFirst":first_sites,"witnessFirst":(p,),"witnessF":(fuel,),"otherF":(other,)}[mode]
                assert min(ds[s][trip.p] for s in sites)+1==min(ds[s][old] for s in sites)
            if phase<2 and trip.p==(p,q)[phase]:phase+=1
        result=trip.verdict()
        assert all(result[k]==run[k] for k in ("outcome","refuels","repairs","steps"))
        steps+=trip.n
    return steps


def main():
    raw=(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines()[500:700]
    members=sorted((HERE/"traces").glob("*.json"))
    assert len(members)==len(raw)==200
    stamps=sha256((HERE/"measure.py").read_bytes()).hexdigest()
    steps=0
    scores={}
    pairs=Counter()
    for line,path in zip(raw,members):
        row=json.loads(line)
        record=json.loads(path.read_bytes())
        assert row["geometry"]==record["geometry"] and record["program"]==stamps
        steps+=verify(row,record)
        pairs[len(record["pairs"])]+=1
        wins={n:r["outcome"]=="SUCCESS" for n,r in record["runs"].items()}
        for name,w in wins.items():
            value=scores.setdefault(name,Counter())
            value["finishes"]+=w
            value["gained"]+=w and not wins["base"]
            value["lost"]+=not w and wins["base"]
    archive=HERE/"physical-trips.zip"
    if not archive.exists():
        tmp=archive.with_suffix(".building")
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
            for path in members:z.write(path,path.name)
        tmp.replace(archive)
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(members) and all(z.read(p.name)==p.read_bytes() for p in members)
    result=dict(train_indices=[500,700],maps=len(raw),episodes=len(raw)*len(scores),checked_actions=steps,
                candidate_pairs=pairs,results=scores,archive=sha256(archive.read_bytes()).hexdigest(),
                measure=stamps,independent=sha256((LAB/"verify-wave4/review.py").read_bytes()).hexdigest())
    (HERE/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":main()
