"""Replay only T01 witnesses. Save observed inputs and future targets in separate files."""
import hashlib
import numpy as np
from common import BlindView,HERE,MOVES,PINS,ROUTES,RUNS,Status,TRAIN,append,bank,environment,records,sha,write
from policy_impl import RADIUS,SIZE,SYMBOL,board_from_view,features


def sample(job):
    i,row,track,role=job
    env=environment(row)
    if len(track)<2 or tuple(track[0])!=env.position:raise ValueError(row["name"])
    samples=[];actions=[];points=[];commands=[]
    for t,(x,y) in enumerate(track[:-1]):
        if env.position!=(x,y) or env.status is not Status.RUNNING:raise ValueError(row["name"])
        nx,ny=track[t+1]
        a=MOVES.index(next(m for m in MOVES if m.value==(nx-x,ny-y)))
        if t%4==0:
            view=BlindView.observe(env.view);b=board_from_view(view)
            local,overview,scalar,legal=features(view,b)
            h,w=b.shape
            memory=SYMBOL[np.frombuffer("".join(view.memory).encode("ascii"),np.uint8)].reshape(h,w)
            window=SYMBOL[np.frombuffer("".join(view.window).encode("ascii"),np.uint8)].reshape(3,3)
            obs=np.array([x,y,view.dx,view.dy,
                          view.fuel_distance if view.fuel_distance is not None else -1,
                          view.repair_distance if view.repair_distance is not None else -1,
                          MOVES.index(view.last_move) if view.last_move is not None else -1,
                          int(view.moved) if view.moved is not None else -1],np.int32)
            tx,ty=track[min(t+RADIUS,len(track)-1)]
            if max(abs(tx-x),abs(ty-y))>RADIUS:raise ValueError("unreachable waypoint")
            point=(ty-y+RADIUS)*SIZE+(tx-x+RADIUS)
            if not (legal[a] and 0<=point<SIZE*SIZE and local.ravel()[point] not in (0,2)):
                raise ValueError("illegal supervision")
            samples.append((memory,window,obs,local,overview,scalar,legal))
            actions.append(a);points.append(point)
        env.step(MOVES[a]);commands.append(str(a))
    if env.status is not Status.SUCCESS or env.position!=tuple(track[-1]):raise ValueError(row["name"])
    out=RUNS/"J01";prefix=f"map-{i:04}"
    xp=out/(prefix+"-observed.npz");yp=out/(prefix+"-targets.npz")
    keys=("memory","window","observation","local","overview","scalar","legal")
    np.savez_compressed(xp,**{k:np.stack(v) for k,v in zip(keys,zip(*samples))})
    np.savez_compressed(yp,action=np.asarray(actions,np.uint8),point=np.asarray(points,np.int16))
    return dict(name=row["name"],family=row["family"],role=role,samples=len(samples),steps=env.steps,
                status=env.status.name,moves="".join(commands),observed=xp.name,targets=yp.name,xsha=sha(xp),ysha=sha(yp))


def main():
    out=RUNS/"J01";out.mkdir(parents=True,exist_ok=False)
    rows=bank(TRAIN)
    if sha(ROUTES)!=PINS[ROUTES]:raise ValueError("modified teacher data")
    labels={r["name"]:r["path"] for r in records(ROUTES)}
    if set(labels)!={r["name"] for r in rows} or len(labels)!=8000:raise ValueError("witness coverage")
    split={}
    for family in sorted({r["family"] for r in rows}):
        names=[r["name"] for r in rows if r["family"]==family]
        if len(names)!=800:raise ValueError(family)
        names.sort(key=lambda name:hashlib.sha256(("47001/"+name).encode()).digest())
        split.update({name:"tune" if i<40 else "held" if i<80 else "fit" for i,name in enumerate(names)})
    write(out/"split.json",split)
    write(out/"inputs.json",dict(train=PINS[TRAIN],teacher=PINS[ROUTES],code=sha(HERE/"data.py"),
          features=sha(HERE/"policy_impl.py"),split=sha(out/"split.json")))
    jobs=((i,r,labels[r["name"]],split[r["name"]]) for i,r in enumerate(rows))
    n=steps=0
    for job in jobs:
        result=sample(job)
        append(out/"index.jsonl",result)
        n+=result["samples"];steps+=result["steps"]
    if (steps,n)!=(407455,104868):raise ValueError("witness lengths or sampling phase changed")
    write(out/"ready.json",dict(maps=len(rows),native_steps=steps,samples=n,index=sha(out/"index.jsonl")))


if __name__=="__main__":
    main()
