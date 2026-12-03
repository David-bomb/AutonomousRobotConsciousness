"""Validate each transformed observation by replaying physical moves on transformed training mazes."""
import json
import random
from collections import Counter
from hashlib import sha256
import torch
from clone_wave4 import HERE,SOURCE,env_for
from maze.environment import Status
from orientation_policy import MOVES,grid,turn,permutations


def main():
    torch.set_num_threads(1)
    rng=random.Random(291128505)
    raw=SOURCE.read_bytes().splitlines()
    count=Counter()
    for i in range(32):
        r=json.loads(raw[7200+i])
        env=env_for(r)
        worlds=[env_for(dict(r,grid=grid(tuple(r["grid"]),t))) for t in range(8)]
        for _ in range(50):
            for t,world in enumerate(worlds):
                assert world.status==env.status and world.view==turn(env.view,t)
                assert (world.refuels,world.repairs)==(env.refuels,env.repairs)
                count["observations"]+=1
            if env.status!=Status.RUNNING:break
            a=rng.randrange(8)
            env.step(MOVES[a])
            for t,world in enumerate(worlds):world.step(MOVES[permutations[t][a]])
            count["physical_transitions"]+=8
            count["blocked_transitions"]+=8*int(not env.moved)
    source=HERE/"orientation_policy.py"
    out=dict(counters=count,policy=sha256(source.read_bytes()).hexdigest(),geometries=32)
    (HERE/"orientation-audit.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out,flush=True)


if __name__=="__main__":main()
