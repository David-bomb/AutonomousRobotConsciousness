"""Reconstruct the native prefix and free tail directly, separately from collection."""
import hashlib
import json
import math
from engine import HERE,OLD,RUNS,WIT,base,c,np,pp,read,save,sha,torch
from maze.grid import wave


def main():
    out=RUNS/"RV01X"
    out.mkdir(exist_ok=False)
    train=c.bank("train")
    witness={r["name"]:r["path"] for r in c.lines(WIT)}
    checks=[]
    sources={}
    torch.set_num_threads(1)
    nets=base.load_net(RUNS/"RV00/initial.pt")
    for arm in "AR":
        root=RUNS/("RV01"+arm)/"u-0001"
        rows=c.lines(root/"episodes.jsonl")
        sources[arm]=[r["name"] for r in rows]
        meta=read(root/"metrics.json")
        ids=read(root/"indices.json")
        assert meta["adam_steps"]==8 and len(ids)==2 and all(len(rr)==512 for rr in ids)
        assert min(min(rr) for rr in ids)>=0 and max(max(rr) for rr in ids)<meta["retained"]
        for i,r in enumerate(rows):
            env=c.env_for(train[r["name"]])
            path=witness[r["name"]]
            depth=(.875 if arm=="R" and i%4 else 0.)
            L=len(path)-1
            cut=min(L-1,int(depth*L))
            assert len(r["prefix"])==cut and tuple(path[0])==env.position and tuple(path[-1])==env.level.goal
            for idx,a in enumerate(r["prefix"],1):
                env.step(base.MOVES[int(a)])
                assert env.moved and env.status is c.Status.RUNNING and env.position==tuple(path[idx])
            v=base.BlindView.observe(env.view)
            arr=(v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,
                 None if v.last_move is None else v.last_move.name,v.moved)
            vh=hashlib.sha256(json.dumps(arr,separators=(",",":")).encode()).hexdigest()
            got=dict(view_sha=vh,pos=list(env.position),steps=env.steps,parity=env.steps%2,remaining=env.limit-env.steps,
                     fuel=env.fuel,health=env.health,repairs=env.repairs,refuels=env.refuels,status=env.status.name)
            assert got==r["boundary"]
            enc=base.Encoder()
            with torch.no_grad():
                lp=(nets(*base.single(enc.encode(v)))[0][0]/c.TEMP).log_softmax(-1)
                diff=abs(float(lp[int(r["moves"][0])])-r["old_lp"][0])
                assert diff<1e-5
            d={p:n for p,n,_ in wave(env.level.grid,[env.level.goal])}
            potentials=[]
            for a in r["moves"]:
                z=d[env.position]
                potentials.append(-.35*min(z/100,1)-.18*np.clip((z-env.fuel)/40,0,1)-.18*np.clip((math.ceil(z/2)-env.health)/25,0,1))
                env.step(base.MOVES[int(a)])
            potentials.append(0.)
            win=int(env.status is c.Status.SUCCESS)
            sr=c.GAMMA*np.array(potentials[1:])-np.array(potentials[:-1])
            sr[-1]+=win
            t=len(r["moves"])
            assert np.allclose(potentials,r["phi"],atol=1e-12,rtol=0) and np.allclose(sr,r["shaped"],atol=1e-12,rtol=0)
            assert r["physical_steps"]==env.steps==cut+t and r["status"]==env.status.name and len(r["old_lp"])==r["steps"]==t
            assert r["refuels"]==env.refuels and r["repairs"]==env.repairs and win==r["success"]
            checks.append(dict(arm=arm,name=r["name"],cut=cut,tail=t,start=got,first_logp_error=diff,
                raw=win,discounted_return=float(c.GAMMA**np.arange(t)@sr)))
    assert sources["A"]==sources["R"] and len(checks)==32 and min(1-1,int(.875*1))==0
    save(out/"checks.json",checks)
    save(out/"summary.json",dict(matches=len(checks),same_maps=True,length_one_cut=0,
         shortest_tail=min(x["tail"] for x in checks),longest_tail=max(x["tail"] for x in checks)))
    times=[read(RUNS/("RV01"+arm)/"summary.json")["metrics"]["active_s"] for arm in "AR"]
    n=min(256,max(128,64*math.floor(2400/(64*sum(times)))))
    save(HERE/"budget.json",dict(N=n,tA_seconds=times[0],tR_seconds=times[1],workers_per_arm=2,
         estimated_remaining_minutes=(n-1)*sum(times)/60,episodes_per_arm=16*n,adam_steps_per_arm=8*n))


if __name__=="__main__":
    main()
