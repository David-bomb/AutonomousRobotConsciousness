"""Verify the stored hypothetical worlds against their actual public root observations."""
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/"runs"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sensors(grid,memory,position):
    h,w=grid.shape
    queue=deque([(tuple(position),0)])
    seen={tuple(position)}
    closest={"F":None,"R":None}
    while queue:
        (x,y),d=queue.popleft()
        char=memory[y][x]
        if char in closest and closest[char] is None:closest[char]=d
        if None not in closest.values():break
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                xx,yy=x+dx,y+dy
                if (xx,yy) in seen or not (0<=xx<w and 0<=yy<h):continue
                if not (grid[yy,xx] and grid[y,xx] and grid[yy,x]):continue
                seen.add((xx,yy))
                queue.append(((xx,yy),d+1))
    return closest["F"],closest["R"]


def expected_reserves(public):
    draws=[(f,h,t) for f,h in ((10,30),(30,6),(26,16),(70,45)) for t in (0,1)]
    last=public["window"][1][1] if public["moved"] else "."
    return [(100 if last=="F" else f,100 if last=="R" else h,t) for f,h,t in draws]


def check():
    assert (RUN/"OP02d-diagnostic-summary.json").is_file()
    shards=[s for s in rows(RUN/"OP02d-shards.jsonl") if s["group"]=="diagnostic"]
    expected_names=json.loads((RUN/"split.json").read_bytes())["diagnostic"]
    assert [n for s in shards for n in s["names"]]==expected_names
    snapshots=rows(RUN/"OP02d-diagnostic-forks.jsonl")
    counted=set()
    sizes=Counter()
    worlds=0
    for shard in shards:
        path=RUN/shard["file"]
        assert sha256(path.read_bytes()).hexdigest()==shard["sha256"]
        with np.load(path,allow_pickle=False) as data:
            for r in snapshots:
                if r["name"] not in shard["names"]:continue
                root=(r["name"],r["step"])
                assert root not in counted
                counted.add(root)
                stem=f"{r['name']}_{r['step']}_"
                boards=data[stem+"long_boards"]
                assert np.array_equal(boards,data[stem+"short_boards"])
                res=data[stem+"long_res"]
                assert np.array_equal(res,data[stem+"short_res"])
                public=r["public"]
                assert np.array_equal(res,expected_reserves(public))
                memory=public["memory"]
                xy=public["position"]
                x,y=xy
                gx,gy=x+public["dx"],y+public["dy"]
                codes=np.array([list(row) for row in memory])
                known=codes!="?"
                roads=codes!="#"
                assert 1<=len(boards)<=4 and len({board.tobytes() for board in boards})==len(boards)
                for board in boards:
                    assert board.shape==known.shape and np.array_equal(board[known],roads[known])
                    assert board[gy,gx] and board[y,x]
                    for j,row in enumerate(public["window"]):
                        for i,c in enumerate(row):
                            xx,yy=x+i-1,y+j-1
                            allowed=0<=xx<board.shape[1] and 0<=yy<board.shape[0] and bool(board[yy,xx])
                            assert allowed==(c!="#")
                    assert sensors(board,memory,xy)==(public["fuel_distance"],public["repair_distance"])
                worlds+=len(boards)
                sizes[len(boards)]+=1
    assert len(counted)==len(snapshots)
    return dict(maps_in_split=len(expected_names),maps_with_selected_root=len({n for n,_ in counted}),
                public_roots=len(counted),worlds=worlds,support_size=sizes,
                both_horizons_same=True,all_known_cells_and_sensors_match=True,resource_law_matches=True)


if __name__=="__main__":
    report=check()
    with (HERE/"V82-AUDIT-1-panels.json").open("x", encoding="utf-8") as file:
        json.dump(report,file,indent=2)
    print(json.dumps(report))
