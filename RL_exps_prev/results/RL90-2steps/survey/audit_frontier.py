"""Check the loss boundary against wall-wait routes and replay the physical branch logs."""
from collections import Counter, deque
import json

import numpy as np

from loss_frontier import DEST, HERE, MOVES, OUT, SOURCE, env_for, observed_input, teacher
from grouped_search import clone
from maze.environment import Status


class WaitAwareTeacher(teacher.Teacher):
    def _first_contacts(self, target):
        # Reverse a positive-length leg ending with a successful move into the station.
        # A blocked action may wait in place without triggering service.
        queue=deque((p,1) for p in self.edges[target])
        found={}
        while queue:
            p,n=queue.popleft()
            key=(p,n%2)
            if key in found:
                continue
            found[key]=n
            if len(self.edges[p])<8:
                queue.append((p,n+1))
            if p not in self.sites:
                queue.extend((q,n+1) for q in self.edges[p] if (q,(n+1)%2) not in found)
        return found


def check_losses(rows):
    totals=Counter()
    differences=[]
    for p in sorted((DEST/"states").glob("*.npz")):
        with np.load(p) as z:
            loss=int(z["loss"])
            if loss<0: continue
            r=rows[int(p.stem)]
            assert r["geometry"]==str(z["geometry"])
        with np.load(OUT/p.name) as b: actions=b["actions"]
        env=env_for(r)
        for a in actions[:loss]:env.step(MOVES[a])
        original=teacher.Teacher(env.level).scores(env)<teacher.INF
        broader=WaitAwareTeacher(env.level).scores(env)<teacher.INF
        a=int(actions[loss])
        assert original.any() and not original[a] and not (original & ~broader).any()
        totals.update(losses=1,original_viable=int(original.sum()),additional_moves=int((broader & ~original).sum()))
        if broader[a]:differences.append([r["geometry"],loss,a])
    return dict(totals),differences


def replay_branches(rows):
    totals=Counter()
    for path in sorted((DEST/"branches").glob("*.json")):
        payload=json.loads(path.read_bytes())
        if not payload["records"]:continue
        row=rows[int(path.stem)]
        with np.load(OUT/path.with_suffix(".npz").name) as b: prefix=b["actions"]
        env=env_for(row)
        pair=(None,None)
        for t in range(payload["loss"]+1):
            v=env.view
            alternatives=payload["records"].get(str(t),{})
            outcomes=[]
            if alternatives:
                _,perm=observed_input(v,pair)
                for canonical,alt in alternatives.items():
                    actions=bytes.fromhex(alt["actions"])
                    assert perm[actions[0]]==int(canonical)
                    side=clone(env)
                    for a in actions:
                        assert side.status==Status.RUNNING
                        side.step(MOVES[a])
                    assert side.status.name==alt["status"] and side.status!=Status.RUNNING
                    outcomes.append(side.status==Status.SUCCESS)
                    totals.update(traces=1,actual_moves=len(actions))
                totals.update(forks=1,contrasts=any(outcomes) and not all(outcomes))
            pair=v.fuel_distance,v.repair_distance
            env.step(MOVES[prefix[t]])
        totals["branched_geometries"]+=1
    return dict(totals)


if __name__=="__main__":
    rows=list(map(json.loads,SOURCE.read_bytes().splitlines()[:2000]))
    assert len(list((DEST/"states").glob("*.npz")))==2000
    exact,differences=check_losses(rows)
    report=dict(wait_aware=exact,changed_chosen_actions=differences)
    if len(list((DEST/"branches").glob("*.npz")))==600:
        report["physical"]=replay_branches(rows)
    (HERE/"frontier-audit.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
