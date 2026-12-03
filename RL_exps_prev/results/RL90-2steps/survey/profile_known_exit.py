"""Locate explicit public exit routes on failed physical training runs before changing the late policy."""
from collections import Counter, deque
from functools import lru_cache
import json

from clone_wave4 import HERE, MOVES, env_for
from policy import ROOT
from maze.grid import destination
from release_phase import fields


@lru_cache(256)
def reaches(memory,goal):
    grid=[r.replace("?", "#") for r in memory]
    gx,gy=goal
    line=list(grid[gy])
    line[gx]="B"
    grid[gy]="".join(line)
    visited={goal}
    queue=deque([goal])
    while queue:
        p=queue.popleft()
        for m in MOVES:
            q=destination(grid,p,m)
            if q is not None and q not in visited:
                queue.append(q)
                visited.add(q)
    return visited


def main():
    geometries={r["geometry"]:r for r in map(json.loads,(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines())}
    paths=[p for split in ("fit","pick") for p in (HERE/"action-search/composed"/split).glob("*.7.json")]
    outcomes,failures=Counter(),[]
    for path in paths:
        log=json.loads(path.read_bytes())
        key=("F" if log["refuels"] else "")+("R" if log["repairs"] else "")
        outcomes[key+"-"+log["outcome"]]+=1
        if log["outcome"]=="SUCCESS": continue
        env=env_for(geometries[log["geometry"]])
        visible=certificate=None
        for a in bytes.fromhex(log["actions"]):
            v=env.view
            if v.position in reaches(v.memory,(v.position[0]+v.dx,v.position[1]+v.dy)):
                if visible is None:visible=[env.steps,env.fuel,env.health]
                if certificate is None and fields(v,False)[1][0]:
                    certificate=[env.steps,env.fuel,env.health]
            env.step(MOVES[a])
        assert env.status.name==log["outcome"]
        failures.append(dict(geometry=log["geometry"],services=key,known_connection=visible,
                             resource_certificate=certificate))
    result=dict(training_only=True,geometry_count=len(paths),outcomes=dict(outcomes),failures=failures)
    (HERE/"known-exit-profile.json").write_text(json.dumps(result,indent=2))
    print(dict(outcomes),sum(r["known_connection"] is not None for r in failures),
          sum(r["resource_certificate"] is not None for r in failures),flush=True)


if __name__=="__main__":main()
