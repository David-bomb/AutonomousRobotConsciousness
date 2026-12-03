"""Registered E-0036 phases, only T00 train and the E-0018 dev bank."""
import argparse
from collections import Counter
import multiprocessing
import time
import traceback

from common import BANKS, HERE, KEYS, ROOT, RUNS, bank, initial, lines, load_net, log, np, partition, read, save, sha, temp, tensors, torch
from episodes import demos, episode, fixed_course, setup
from learn import imitate, reinforce

PHASES=("TB00","TB01p","TB01d","TB02","TB02D","TB03p","TB03t","TB04","TB04a","TB05")


def collect(out,phase,pool,groups):
    labels=("pilot",) if phase=="TB01p" else ("fit","hold")
    metrics={}
    for label in labels:
        jobs=[(n,label) for n,_ in groups[label]]
        counts,all_samples=[],[]
        for rec,samples in pool.imap(demos,jobs):
            log(out/(label+".jsonl"),rec)
            counts.append(len(samples))
            all_samples.extend(samples)
        if not all_samples:
            raise RuntimeError(f"No demonstration samples for {label}")
        values={k:np.stack(v) for k,v in zip(KEYS,zip(*all_samples),strict=True)}
        np.savez_compressed(out/(label+".npz"),counts=np.asarray(counts),**values)
        metrics[label]=dict(maps=len(jobs),samples=len(all_samples),success=sum(n>0 for n in counts))
    return metrics


def held(out,pool,path):
    rows=lines(RUNS/"TB01d/hold.jsonl")
    net=load_net(path)
    with np.load(RUNS/"TB01d/hold.npz",allow_pickle=False) as d:
        offset=0
        for r,num in zip(rows,d["counts"],strict=True):
            n=int(num)
            if not n:
                continue
            ix=slice(offset,offset+n)
            x,prior,valid,guard,k,goal,desc=tensors([d[v][ix] for v in KEYS])
            with torch.no_grad():
                t,m=net(x,prior,valid,guard)
                _,u=net(x,prior,valid,valid)
            for j,s in enumerate(r["points"]):
                kind=int(k[j])
                a=int(m[j,kind].argmax())
                b=int(u[j,kind].argmax())
                log(out/"points.jsonl",dict(name=r["name"],**s,free_type=int(t[j].argmax()),guarded=a,plain=b,
                    certified=bool(x[j,a,kind,21]),fallback=bool(x[j,a,kind,24]),
                    legal=int(valid[j,:,kind].sum()),candidates=int(guard[j,:,kind].sum()),
                    guarded_address=bool(goal[j,a]),plain_address=bool(goal[j,b]),
                    guarded_station=bool(desc[j,a]),plain_station=bool(desc[j,b])))
            offset+=n
        if offset!=len(d["kind"]):
            raise ValueError("Held samples misaligned")
    count=0
    for r in pool.imap(fixed_course,[(r,path) for r in rows]):
        log(out/"courses.jsonl",r)
        for a,b in zip(r["cases"][::2],r["cases"][1::2],strict=True):
            if a["start"]!=b["start"] or a["kind"]!=b["kind"]:
                raise ValueError("Held course starts differ")
            count+=1
    return dict(maps=len(rows),points=offset,paired_courses=count)


def main(phase):
    out=RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    try:
        torch.set_num_threads(1)
        split="dev" if phase in ("TB00","TB02D","TB04","TB04a") else "train"
        data=bank(split)
        source=read(HERE/"source-lock.json")
        if any(sha(ROOT/name)!=h for name,h in source.items()):
            raise ValueError("Frozen sources differ")
        path=None
        if phase in ("TB02D","TB03p"):
            path=RUNS/"TB02/final.pt"
        elif phase=="TB03t":
            path=RUNS/"TB03p/step-01.pt"
        elif phase in ("TB04","TB04a","TB05"):
            path=RUNS/"TB03t/step-10.pt"
        save(out/"manifest.json",dict(phase=phase,split=split,bank=BANKS[split][1],
            source=source,weights=sha(path) if path else None,workers=2,
            temperature=temp(),time=time.time(),torch=str(torch.__version__)))
        if phase=="TB02":
            metrics=imitate(out,False)
        else:
            pilot_sec=read(RUNS/"TB01p/summary.json")["seconds"] if phase=="TB01d" else 0
            groups=partition(data,18 if pilot_sec<=150 else 8) if split=="train" else None
            with multiprocessing.get_context("spawn").Pool(2,initializer=setup,initargs=(split,)) as pool:
                if phase in ("TB01p","TB01d"):
                    metrics=collect(out,phase,pool,groups)
                elif phase.startswith("TB03"):
                    metrics=reinforce(out,phase,pool,groups)
                elif phase=="TB05":
                    metrics=held(out,pool,path)
                else:
                    rows=[]
                    for row,_ in pool.imap(episode,[(n,path,phase!="TB04a",None) for n in data]):
                        log(out/"episodes.jsonl",row)
                        rows.append(row)
                    metrics=dict(n=len(rows),success=sum(r["success"] for r in rows),terminal=dict(Counter(r["status"] for r in rows)))
                    if phase=="TB00":
                        torch.save(initial().state_dict(),out/"initial.pt")
            if phase=="TB01p":
                metrics["collection_seconds"]=time.monotonic()-start
                metrics["cuda"]=imitate(out,True)
        metrics.update(seconds=time.monotonic()-start,temperature_end=temp(),artifacts={p.name:sha(p) for p in out.iterdir()})
        save(out/"summary.json",metrics)
        print(phase,metrics.get("success",metrics.get("samples",metrics.get("episodes",metrics.get("paired_courses")))),
              round(metrics["seconds"],1),flush=True)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("phase",choices=PHASES)
    main(args.parse_args().phase)
