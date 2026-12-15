"""Офлайн-проверка реальных команд E94. Веса и исполняемая среда не используются."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OFFSETS = ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def records(path):
    with path.open(encoding="utf-8") as file:
        yield from (json.loads(line) for line in file)


def bank(path):
    levels = {}
    for row in records(path):
        grid = row["grid"]
        width, height = len(grid[0]), len(grid)
        positions = [(i % width, i // width) for i, c in enumerate("".join(grid)) if c == "A"]
        assert len(positions) == 1
        levels[row["name"]] = (grid, width, height, positions[0], row["fuel"], row["health"])
    return levels


def replay(row, level):
    grid,w,h,(x,y),fuel,health = level
    seen = set()
    def window():
        return {(col,line) for line in range(max(0,y-1),min(h,y+2))
                for col in range(max(0,x-1),min(w,x+2))}
    seen.update(window())
    last_new = bumps = refuels = repairs = 0
    status = "RUNNING"
    commands = row["commands"]
    for t,command in enumerate(commands,1):
        assert status == "RUNNING", (row["name"],t,status)
        dx,dy = OFFSETS[int(command)]
        col,line = x+dx,y+dy
        open_cell = 0<=col<w and 0<=line<h and grid[line][col]!="#"
        moved = open_cell and (not dx or not dy or (grid[y][col]!="#" and grid[line][x]!="#"))
        fuel -= 1
        health -= int(t % 2 == 0)
        if moved:
            x,y = col,line
            symbol = grid[y][x]
            if symbol == "F":
                fuel = 100
                refuels += 1
            elif symbol == "R":
                health = 100
                repairs += 1
            before = len(seen)
            seen.update(window())
            if len(seen)>before:
                last_new=t
        else:
            bumps+=1
        if grid[y][x]=="B":
            status="SUCCESS"
        elif fuel==0:
            status="EMPTY"
        elif health==0:
            status="BROKEN"
        elif t==8*w*h:
            status="LIMIT"
    expected=(status,len(commands),bumps,refuels,repairs,len(commands)-last_new)
    actual=tuple(row[k] for k in ("status","steps","bumps","refuels","repairs","stale"))
    assert expected==actual and abs(row["coverage"]-len(seen)/(w*h))<1e-12,(row["name"],expected,actual)


def main():
    train=bank(HERE.parent/"E-0093/data/train.jsonl")
    dev=bank(HERE.parent/"E-0018/data/dev.jsonl")
    output=RUNS/"C94-TRACE-PHYS"
    output.mkdir(exist_ok=True)
    for cfg in sorted(RUNS.glob("*/config.json")):
        run=cfg.parent
        result=run/"result.json"
        target=output/(run.name+".json")
        if not result.is_file() or target.exists():
            continue
        stages=[(run/"episodes.jsonl",train),(run/"partial.jsonl",train)]
        stages.extend((path,dev) for path in sorted(run.glob("*-dev.jsonl")))
        counts={}
        for path,levels in stages:
            episodes=steps=0
            for row in records(path):
                replay(row,levels[row["name"]])
                episodes+=1
                steps+=row["steps"]
            counts[path.name]=dict(episodes=episodes,commands=steps,
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        data=dict(run=run.name,sources=counts,matched=True,
                  result_sha256=hashlib.sha256(result.read_bytes()).hexdigest())
        temp=target.with_suffix(".tmp")
        temp.write_text(json.dumps(data,indent=2),encoding="utf-8")
        temp.replace(target)
        print(run.name,sum(s["commands"] for s in counts.values()),flush=True)


if __name__=="__main__":
    main()
