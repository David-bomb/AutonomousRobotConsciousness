"""Промежуточные учебные карты из тех же геометрий E-0103. Только подготовка данных."""
from collections import Counter
import sys

from protocol import HERE, course, digest, identity, read
from service_course import task as side_branch
sys.path.insert(0,str(HERE.parent/"E-0018/audit"))
from audit_splits import shape


def inline(row, symbol):
    grid = tuple(row["grid"])
    a, b = (course.locate(grid, ch) for ch in "AB")
    dx,dy = (b[0]>a[0])-(b[0]<a[0]),(b[1]>a[1])-(b[1]<a[1])
    if abs(dx)+abs(dy)!=1:
        return None
    original = course.locate(grid,symbol)
    offset = (original[0]-a[0])*dx + (original[1]-a[1])*dy
    def at(k):
        return a[0]+k*dx,a[1]+k*dy
    start,station,goal = at(offset-1),at(offset),at(offset+2)
    other_symbol = "F" if symbol=="R" else "R"
    other = course.locate(grid,other_symbol)
    if other in {start,station,goal}:
        return None
    cells = [list(line.translate(str.maketrans("ABFR","...."))) for line in grid]
    for ch,(x,y) in (("A",start),(symbol,station),("B",goal),(other_symbol,other)):
        if not (0<=y<len(cells) and 0<=x<len(cells[y])) or cells[y][x]!=".":
            return None
        cells[y][x]=ch
    return dict(row,name=f"{row['name']}-bridge-inline-{symbol}",grid=["".join(line) for line in cells],
                shortest=3, fuel=1 if symbol=="F" else 100, health=1 if symbol=="R" else 100,
                required=symbol, stage=4, parent=row["name"])


def prepare():
    data = read(HERE/"train-pools.json")
    banned = {shape(r["grid"]) for r in course.bank("stage")+course.assess_rows("dev")}
    results = {label:{} for label in ("inline","turn1","turn2","turn3","two")}
    rejected = Counter()
    for row in data["4"]+data["5"]:
        if not row.get("required"):
            continue
        assert "train" in row["name"] and shape(row["grid"]) not in banned
        symbol=row["required"][0]
        # The source puts the first service in travel order; choose only examples with the requested service.
        for label in results:
            if label == "inline":
                example = inline(row,symbol)
            elif label == "two":
                if len(row["required"])!=2:
                    continue
                example = side_branch(row,3)
            else:
                level = int(label[-1])
                example = side_branch(row,level)
            if not example or not example["required"] or example["required"][0]!=symbol:
                rejected["construction_or_wrong_order"]+=1
                continue
            if label!="two" and len(example["required"])!=1:
                continue
            if shape(row["grid"]) != shape(example["grid"]):
                raise ValueError("Bridge changed the parent geometry")
            ride=course.CourseRide(example)
            if ride.shortest is None:
                rejected["unreachable"]+=1
                continue
            # Prove every advertised service is necessary with its cells still traversable.
            necessary=True
            for ch in example["required"]:
                check=dict(example,grid=[line.replace(ch,".") for line in example["grid"]])
                if course.CourseRide(check).shortest is not None:
                    necessary=False
            if not necessary:
                rejected["optional_service"]+=1
                continue
            key=identity(example)
            results[label][key]=dict(example,task_id=key,feasible_length=ride.shortest,bridge=label)
    report = {}
    release = {}
    for label,rows in results.items():
        release[label]=list(rows.values())
        assert len(rows)>0
        report[label]=dict(n=len(rows),services=dict(Counter(r["required"] for r in rows.values())),
                           lengths=sorted({r["feasible_length"] for r in rows.values()}))
    folder = HERE/"service-bridge"
    course.register(folder/"train.json",release)
    course.register(folder/"check.json",dict(train=digest(folder/"train.json"), source=digest(HERE/"train-pools.json"),
                    script=digest(HERE/"service_bridge.py"), reports=report, rejected=rejected))
    print(report, dict(rejected), flush=True)


if __name__=="__main__":
    prepare()
