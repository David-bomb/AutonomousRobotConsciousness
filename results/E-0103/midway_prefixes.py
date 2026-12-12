"""После переноса старта проверить финиш при общем начале в 0, 1, 2 и 4 команды."""
from pathlib import Path
from collections import Counter
from copy import deepcopy
import torch

from midway_reset import OUT as BANK, SOURCE, BANDS, LEADER, moved
from protocol import HERE,course,digest,read
from teacher_fork_probe import choose_many
from train_policy_drift import network
from frontier_data import FOLDER
from maze.grid import wave

OUT=HERE/"midway-prefixes"
CUTS=(0,1,2,4)


def paired(row,baseline,ref):
    grid=row["grid"]
    goal=course.locate(grid,"B")
    dist={p:d for p,d,_ in wave(tuple(grid),[goal])}
    states={}
    for band,z in baseline.items():
        if z["reason"]!="pair": continue
        t=z["t"]
        v=moved(row,tuple(z["position"]),dist)
        assert v["task_id"]==z["task"]
        for context,task in (("continue",row),("reset",v)):
            e=course.CourseRide(task)
            if context=="continue":
                for c in ref["commands"][:t]:assert not e.step(int(c))[1]
            for i in range(5):
                if i in CUTS:states[band,context,i]=deepcopy(e)
                if i<4:assert not e.step(int(ref["commands"][t+i]))[1]
    return states


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    root=read(BANK/"registration.json")
    cert=read(BANK/"result.json")
    assert root["actor"]==digest(LEADER/"weights.pt") and root["source"]==digest(SOURCE)
    assert root["code"]==digest(HERE/"midway_reset.py") and root["train"]==digest(FOLDER/"train.json")
    actor=network(LEADER/"weights.pt")
    tasks={t["task_id"]:t for t in read(FOLDER/"train.json")["native"]}
    tapes=read(SOURCE)["maps"]
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),cuts=CUTS,source=digest(BANK/"result.json"),
        design="Same 700 short and 530 long pairs. Replay the first 0, 1, 2, or 4 observed commands at the cutoff "
               "in both sessions, then use a single greedy Navigator39. Require both zero-cut records to match. "
               "Report gains, losses and the subset originally lost under reset, no learning or nomination."))
    stats={b:{f"{ctx}{i}":Counter()for ctx in ("continue","reset") for i in CUTS} for b in BANDS}
    hashes={}
    cost=Counter()
    for name,sha in cert["files"].items():
        if (HERE/"verified-target.json").exists():return
        file=BANK/"groups"/name
        assert sha==digest(file)
        before=read(file)
        out=OUT/"groups"/name
        if not out.exists():
            envs={}
            for tid,z in before.items():
                samples=paired(tasks[tid],z,tapes[tid]["verified"])
                envs.update({(tid,*k):e for k,e in samples.items()})
            active=list(envs)
            cache={}
            while active:
                views=[envs[k].view()for k in active]
                choose_many(actor,views,cache)
                active=[k for k,v in zip(active,views,strict=True)if not envs[k].step(cache[v])[1]]
            result={t:{}for t in before}
            for (tid,band,ctx,i),e in envs.items():result[tid].setdefault(band,{})[ctx+str(i)]=e.record()
            course.register(out,result)
        after=read(out)
        assert set(after)==set(before)
        hashes[name]=digest(out)
        for tid,z in before.items():
            for band,v in z.items():
                if v["reason"]!="pair":continue
                t=v["t"]
                seq=tapes[tid]["verified"]["commands"]
                lost=bool(v["continue"]["success"] and not v["reset"]["success"])
                cost.update(initial=t,forced=8)
                for ctx in ("continue","reset"):
                    for i in CUTS:
                        stat=stats[band][ctx+str(i)]
                        rec=after[tid][band][ctx+str(i)]
                        base=v[ctx]
                        if i==0:assert rec==base
                        prefix=seq[:t+i] if ctx=="continue" else seq[t:t+i]
                        assert rec["commands"].startswith(prefix)
                        if base["commands"].startswith(prefix):assert rec==base
                        win=bool(rec["success"])
                        cost.update(greedy=rec["steps"]-len(prefix),rides=1)
                        stat.update(n=1,wins=win,originally_lost=lost,won_in_lost=lost and win,
                                    gains=win and not base["success"],losses=base["success"] and not win,
                                    reward=rec["actual_return"],steps=rec["steps"]-len(prefix))
    for band,metrics in stats.items():
        assert all(v["n"]==cert["profiles"][band]["pair"] and v["originally_lost"]==cert["profiles"][band]["lost"]for v in metrics.values())
        print(band,[(k,v['wins'],v['won_in_lost'],v['gains'],v['losses'])for k,v in metrics.items()],flush=True)
    print(cost,flush=True)
    course.register(OUT/"result.json",dict(code=digest(OUT/"registration.json"),profiles=stats,files=hashes,cost=cost))


if __name__=="__main__":main()
