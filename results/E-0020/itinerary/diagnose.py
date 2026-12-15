"""D00 offline dev-only bounds with privileged geometry; never imported by the policy."""
from collections import Counter
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "results/E-0018")]
from train import MOVES, bank, append
from maze.environment import Environment, Status
from maze.grid import destination, locations, wave


def main():
    cases = bank("dev")
    saved = [json.loads(s) for s in (HERE/"runs/I00/initial.jsonl").read_text().splitlines()]
    out = HERE/"runs/D00"
    out.mkdir(exist_ok=False)
    counters = {str(w):Counter() for w in (.5, 1, 1.65, 3)}
    for (family, level), baseline in zip(cases, saved, strict=True):
        assert level.title == baseline["name"]
        fuels, repairs = (locations(level.grid, symbol) for symbol in "FR")
        nodes = [level.start, level.goal, *fuels, *repairs]
        fields = {p:{q:d for q,d,_ in wave(level.grid, [p])} for p in nodes}
        pos = level.start
        path = [pos]
        for a in baseline["moves"]:
            pos = destination(level.grid, pos, MOVES[int(a)]) or pos
            path.append(pos)
        stop = fields[level.goal][pos]
        options = [()] + [(p,) for p in fuels+repairs] + [(p,q) for f in fuels for r in repairs
                                                          for p,q in ((f,r),(r,f))]
        candidates = []
        for order in options:
            length = 0
            visit = {}
            current = level.start
            for target in (*order, level.goal):
                length += fields[current][target]
                visit[level.grid[target[1]][target[0]]] = length
                current = target
            delay = (visit.get("F", length) if fuels else 0) + (visit.get("R", length) if repairs else 0)
            candidates.append((length, delay, order))
        record = dict(name=level.title, family=family, status=baseline["status"],
                      direct=fields[level.goal][level.start], remaining=stop,
                      unique=len(set(path)), steps=len(path)-1,
                      f=baseline["refuels"], r=baseline["repairs"],
                      initial_f=level.fuel, initial_r=level.health, oracle={})
        for weight in (.5, 1, 1.65, 3):
            _, _, order = min(candidates, key=lambda a:a[0]+weight*a[1])
            env = Environment(level)
            seq = []
            for target in (*order,level.goal):
                while env.status is Status.RUNNING and env.position != target:
                    distances = fields[target]
                    action = next(a for a in MOVES
                                  if distances.get(destination(level.grid,env.position,a),1e9)
                                  < distances[env.position])
                    seq.append(str(MOVES.index(action)))
                    env.step(action)
            counters[str(weight)][env.status.name] += 1
            record["oracle"][str(weight)] = dict(order=order, status=env.status.name, moves="".join(seq))
        append(out/"outcomes.jsonl",record)
    append(out/"summary.jsonl",counters)
    print(counters)


if __name__ == "__main__":
    main()
