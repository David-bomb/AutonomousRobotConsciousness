"""V68-MATH-1. Check final-window handling and ambiguity on independent walks."""
from pathlib import Path
import json
import sys

from v_tree import scenario

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "results/E-0018"), str(ROOT)]
from history68 import infer
from maze.interface import Move
from policy import BlindView


def view(memory, pos, goal, last, f=None, r=None):
    x,y = pos
    win = tuple(row[x-1:x+2] for row in memory[y-1:y+2])
    return BlindView(tuple(memory),win,pos,goal[0]-x,goal[1]-y,f,r,last,True)


def extract(result, start=None):
    if result["reason"] != "ok":
        return result
    return {**{k:result[k] for k in ("reason","nodes","core","broad")},
            "fixed_start": next(o for o in result["candidates"] if o["s"] == start)}


def main():
    ref = json.loads((HERE / "V68-MATH-1-oracle.json").read_bytes())
    u = tuple(ref["u"]["memory"])
    endpoint = extract(infer(view(u,(4,2),(4,0),Move.NORTH)),(2,2))
    middle = extract(infer(view(u,(3,4),(4,0),Move.WEST)),(2,2))
    arms = extract(infer(view(ref["t"]["memory"],(3,4),(3,5),Move.SOUTH,3,3)),(3,3))
    row = arms.get("fixed_start", {})
    checks = dict(endpoint_exact=endpoint.get("fixed_start",{}).get("length") == ref["u"]["walks"]["minimum"],
                  removed_group=endpoint["reason"] == "ok",
                  retained_group=middle["reason"] == "disconnected-group" and len(middle.get("observers",[])) >= 2,
                  both_services=arms["broad"] == [1,2] and row.get("order") == (0.,.5,.5),
                  minimum=row.get("length") == ref["t"]["walks"]["minimum"], age=row.get("age") == 3)
    out = dict(checks=checks, endpoint=endpoint, middle=middle, arms=arms)
    with (HERE / "V68-MATH-1-decoder.json").open("x", encoding="utf-8") as f:
        json.dump(out,f,indent=2)
    print(json.dumps(out))
    return not all(checks.values())


if __name__ == "__main__":
    raise SystemExit(main())
