"""Run one branch per independent CUDA process; budget boundaries and interrupted saves are immutable."""
import argparse
import msvcrt
import os
import time
from pathlib import Path
import numpy as np
from core107 import H,DONOR,ZIP,engine,verify,digest,bind,decode,check,pinned,SEED
from fitting107 import TRAIN,W_NAMES,A_NAMES,Stream,CHUNK,registration,registered
from store107 import Store,snapshot,install,accepted_w


def run(label,resume):
    check(verify()["archive"]==ZIP,"Archive")
    torch,_,policy=engine(cuda=True)
    from cuda_profile import require_strict
    if not TRAIN.exists():
        check(label=="W-old" and not resume,"Missing registration")
        bind(TRAIN,registration())
    reg=registered()
    home=H/"runs"/label
    stream=Stream(label)
    origin,source=accepted_w(stream) if stream.extra else (None,None)
    check(resume==home.exists(),"Must explicitly resume an existing branch")
    home.mkdir(parents=True,exist_ok=resume)
    bind(home/"run.json",dict(label=label,registration=reg,parent=origin[0] if origin else None))
    with (home/"lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        log=Store(stream,origin)
        torch.manual_seed(SEED)
        net=policy.Navigator().cuda()
        adam=torch.optim.Adam(net.parameters(),lr=.0001)
        rng=np.random.default_rng(SEED)
        if resume:
            source=log.recover()
            print("confirmed",source["step"],log.rejected,flush=True)
        if source is not None:
            install(torch,net,adam,rng,source)
            total=source["sum_loss"]
            step=source["step"]
        else:
            net.load_state_dict(decode(pinned(DONOR/"weights.pt").read_bytes())["state"])
            step,total=0,0.
        if not resume:
            log.commit(snapshot(torch,net,adam,rng,step,total),[],[])
        t0=time.monotonic()
        print(label,"start",step,log.frames[-1][0],flush=True)
        net.train()
        while step<stream.budgets[-1]:
            indices=[]
            losses=[]
            for _ in range(CHUNK):
                idx=stream.sample(rng)
                loss=stream.objective_step(torch,net,adam,idx)
                total+=loss
                step+=1
                indices.append(idx)
                losses.append(loss)
            require_strict(torch)
            check(len(adam.state)==10 and all(v["exp_avg"].is_cuda and v["exp_avg_sq"].is_cuda for v in adam.state.values()),"Adam device")
            key,rec,_=log.commit(snapshot(torch,net,adam,rng,step,total),indices,losses)
            if step in stream.budgets or step%1024==0:
                print(label,step,"mean",round(total/step,7),"seconds",round(time.monotonic()-t0,2),"net",rec["parts"]["net"][:12],flush=True)
        bind(home/"closed.json",dict(registration=reg,label=label,last=step,key=log.frames[-1][0],parent=origin[0] if origin else None))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("label",choices=W_NAMES+A_NAMES)
    cli.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    run(args.label,args.resume)
