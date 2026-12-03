import argparse
import math
import multiprocessing
import subprocess
import time
import traceback
from statistics import median
from common import BANKS, HERE, LIMIT, ROOT, RUNS, bank, load_net, log, np, read, save, schedule, sha, torch
from ppo import Critic,update
from rollout import rollout,setup


def memory_info():
    cmd=["nvidia-smi","--query-gpu=temperature.gpu,utilization.gpu,memory.free","--format=csv,noheader,nounits"]
    try:
        return [int(a.strip()) for a in subprocess.check_output(cmd,text=True,timeout=10).split(",")]
    except (ValueError,subprocess.SubprocessError,OSError):
        return None


def snapshot(path,model):
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path)


def target_budget():
    durations=[read(RUNS/"P01s"/f"u-{u:04}"/"metrics.json")["seconds"] for u in range(2,9)]
    typical=median(durations)
    n=min(768,max(256,32*math.ceil(4500/(32*typical))))
    return dict(N=n,short_seconds=durations,median_seconds=typical,
                predicted_training_minutes=n*typical/60,predicted_remaining_minutes=(n-8)*typical/60,
                episodes=32*n,checkpoints=[n//4,n//2,n])


def main(phase,workers):
    out=RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    try:
        lock=read(HERE/"training-lock.json")
        if not all(sha(ROOT/k)==v for k,v in lock.items()):
            raise ValueError("Training source lock changed")
        torch.set_num_threads(1)
        torch.manual_seed(3903)
        torch.cuda.set_per_process_memory_fraction(min(1.,LIMIT/torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
        order=schedule(bank("train"))
        rng=np.random.default_rng(3903)
        source=RUNS/"P00/initial.pt"
        previous=None
        if phase=="P01p":
            assert read(RUNS/"P00/summary.json")["identical_g05"]==100
            assert read(RUNS/"P00-sanity/summary.json")["addresses"]==[1,2]
            lo,hi=1,1
        elif phase=="P01s":
            previous=RUNS/"P01p/u-0001"
            lo,hi=2,8
        else:
            previous=RUNS/"P01s/u-0008"
            budget=target_budget()
            if budget!=read(HERE/"budget.json"):
                raise ValueError("Budget differs from registered calculation")
            lo,hi=9,budget["N"]
        if previous is not None:
            source=previous/"actor.pt"
        actor=load_net(source).cuda().train()
        critic=Critic().cuda()
        optimizer=torch.optim.Adam([dict(params=actor.parameters(),lr=1.e-4),dict(params=critic.parameters(),lr=.0007)])
        if previous is not None:
            meta=read(previous/"metrics.json")
            if sha(source)!=meta["actor_sha256"] or sha(previous/"resume.pt")!=meta["resume_sha256"]:
                raise ValueError("Previous checkpoint changed")
            state=torch.load(previous/"resume.pt",map_location="cuda",weights_only=True)
            critic.load_state_dict(state["critic"])
            optimizer.load_state_dict(state["adam"])
            rng.bit_generator.state=state["rng"]
            if state["update"]+1!=lo or state["next_name"]!=order[(lo-1)*32]:
                raise ValueError("Recovered state differs")
        save(out/"manifest.json",dict(phase=phase,source=str(source.relative_to(HERE)),sha256=sha(source),
                 bounds=[lo,hi],bank=BANKS["train"][1],workers=workers,started=time.time(),gpu=torch.cuda.get_device_name(),
                 torch=str(torch.__version__),limit=LIMIT,hardware=memory_info(),lock=lock))
        seen=set(order[:32*(lo-1)])
        with multiprocessing.get_context("spawn").Pool(workers,initializer=setup,initargs=("train",)) as pool:
            for u in range(lo,hi+1):
                begin=time.monotonic()
                folder=out/f"u-{u:04}"
                folder.mkdir()
                jobs=[(order[i],source,False,i) for i in range((u-1)*32,u*32)]
                collected=[]
                for rec,bundle in pool.imap(rollout,jobs,chunksize=1):
                    log(folder/"episodes.jsonl",rec)
                    collected.append((rec,bundle))
                collection=time.monotonic()-begin
                torch.cuda.synchronize()
                train_start=time.monotonic()
                info=update(actor,critic,optimizer,collected,rng,u==1)
                torch.cuda.synchronize()
                gpu_stage=time.monotonic()-train_start
                source=folder/"actor.pt"
                snapshot(source,actor)
                torch.save(dict(critic=critic.state_dict(),adam=optimizer.state_dict(),rng=rng.bit_generator.state,
                           update=u,next_name=order[u*32]),folder/"resume.pt")
                if u==1:
                    check=torch.load(folder/"resume.pt",weights_only=True,map_location="cpu")
                    restored=np.random.default_rng()
                    restored.bit_generator.state=check["rng"]
                    rng_clone=np.random.default_rng()
                    rng_clone.bit_generator.state=rng.bit_generator.state
                    if check["next_name"]!=order[32] or not np.array_equal(restored.permutation(19),rng_clone.permutation(19)):
                        raise ValueError("Pilot optimizer/RNG recovery failed")
                    if any(not torch.equal(val.detach().cpu(),check["adam"]["state"][k][attr]) for k,entry in
                           optimizer.state_dict()["state"].items() for attr,val in entry.items() if isinstance(val,torch.Tensor)):
                        raise ValueError("Pilot Adam changed on restore")
                records=[r for r,_ in collected]
                seen.update(r["name"] for r in records)
                info.update(update=u,success=sum(r["success"] for r in records),n_episodes=len(records),
                    unique=len(seen),completed=u*32,outside=sum(r["outside"].count("1") for r in records),
                    max_telescope=max(r["telescoping_error"] for r in records),
                    actor_sha256=sha(source),resume_sha256=sha(folder/"resume.pt"),episodes_sha256=sha(folder/"episodes.jsonl"),
                    collection_seconds=collection,gpu_stage_seconds=gpu_stage,seconds=time.monotonic()-begin)
                save(folder/"metrics.json",info)
                log(out/"updates.jsonl",info)
                save(out/"latest.json",dict(update=u,complete=u==hi,metrics=str((folder/"metrics.json").relative_to(out))))
                print(phase,u,info["success"],round(info["seconds"],2),info["unique"],flush=True)
                del collected,records
        save(out/"summary.json",dict(first=lo,last=hi,episodes=32*(hi-lo+1),total=32*hi,unique=len(seen),
                seconds=time.monotonic()-started,reserved=torch.cuda.max_memory_reserved(),hardware=memory_info()))
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("P01p","P01s","P03"))
    p.add_argument("--workers",type=int,choices=(1,2,3,4),default=4)
    a=p.parse_args()
    main(a.phase,a.workers)
