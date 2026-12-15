"""FL06C/G. Intervene only on proven positive service in original G05."""
import argparse
from functools import lru_cache
import multiprocessing
from types import SimpleNamespace
import time
import traceback
from experiment import BANKS,G,HERE,RUNS,bank,env_for,lines,load,log,save,setup,sha
from policy_impl import BlindView,MOVES,certificate,foundation,guarded,route
from maze.environment import Status


class PositiveRoutes(route.RouteEncoder):
    def _encode(self, view):
        x,y=view.position
        goal=(y+view.dy)*len(view.memory[0])+x+view.dx
        geom=list(self.geometry(view.memory,goal))
        seen=geom[4].copy()
        for k,flags in enumerate(certificate(view),1):
            if flags[2]:
                seen[k]=1.
        geom[4]=seen
        proxy=SimpleNamespace(single=self.single,geometry=lambda memory,goal:geom)
        return route.RouteEncoder._encode(proxy,view)


def load_policy(weights_path):
    canonical=G.parent/"runs/G05-u12.pt"
    if sha(weights_path)!=sha(canonical):
        raise ValueError("Expected frozen original G05")
    actor=guarded.GuardedPolicy(foundation())
    actor.route=PositiveRoutes()
    return actor


def episode(job):
    row,phase=job
    env=env_for(row)
    if phase=="FL06G":
        actor=load_policy(G.parent/"runs/G05-u12.pt")
    else:
        actor=guarded.GuardedPolicy(foundation())
    choose=lru_cache(maxsize=128)(actor)
    seq=[]
    while env.status is Status.RUNNING:
        a=choose(BlindView.observe(env.view))
        seq.append(str(MOVES.index(a)))
        env.step(a)
    return dict(name=row["name"],family=row["family"],status=env.status.name,
                success=env.status is Status.SUCCESS,steps=env.steps,moves="".join(seq))


def main(phase):
    out=RUNS/phase
    out.mkdir(exist_ok=False)
    try:
        ref=G.parent/"runs/G05-u12-dev.jsonl"
        assert sha(ref)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
        if phase=="FL06G" and load(RUNS/"FL06C/summary.json")["exact"]!=100:
            raise RuntimeError("FL06C did not reproduce G05")
        base={r["name"]:r for r in lines(ref)}
        data=bank("dev")
        save(out/"inputs.json",dict(phase=phase,started=time.time(),weights=sha(G.parent/"runs/G05-u12.pt"),
            dev=BANKS["dev"][1],code={p.name:sha(p) for p in (HERE/"native_increment.py", HERE/"policy_impl.py")},reference=sha(ref)))
        rows=[]
        with multiprocessing.get_context("spawn").Pool(2,initializer=setup) as pool:
            for r in pool.imap(episode,[(row,phase) for row in data]):
                log(out/"episodes.jsonl",r)
                rows.append(r)
        gained=[r["name"] for r in rows if r["success"]>base[r["name"]]["success"]]
        lost=[r["name"] for r in rows if r["success"]<base[r["name"]]["success"]]
        exact=sum(all(r[k]==base[r["name"]][k] for k in ("moves","steps","status")) for r in rows)
        save(out/"summary.json",dict(n=len(rows),success=sum(r["success"] for r in rows),gained=gained,
                 lost=lost,exact=exact,episodes_sha256=sha(out/"episodes.jsonl")))
        if phase=="FL06C" and exact!=100:
            raise RuntimeError("Archive differs")
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("FL06C","FL06G"))
    main(p.parse_args().phase)
