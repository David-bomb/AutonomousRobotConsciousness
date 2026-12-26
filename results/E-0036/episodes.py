from common import Actor, BlindView, MOVES, Status, bank, env_for, load_net, np, torch


def setup(split):
    global BANK, SPLIT
    torch.set_num_threads(1)
    BANK,SPLIT=bank(split),split


def demos(task):
    if SPLIT!="train":
        raise ValueError("Teacher is T00-only")
    from teacher import collect
    name,split=task
    row=BANK[name]
    return collect(env_for(row),split,name,row["family"])


def sensor(v,k):
    return (None,v.fuel_distance,v.repair_distance)[k]


def choice(rng,p):
    ar=p.numpy().astype(float)
    return int(rng.choice(len(ar),p=ar/ar.sum()))


def episode(task):
    name,weights,guard,seed=task
    row=BANK[name]
    env=env_for(row)
    actor=Actor(load_net(weights),guard=guard)
    rng=None if seed is None else np.random.default_rng(seed)
    if rng is not None and SPLIT!="train":
        raise ValueError("Development uses deterministic actions")
    seq,types,changes,cert,fall,stations=[],[],[],[],[],[]
    replay=[]
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view)
        t,m=actor.scores(v)
        pack=actor.encoder.encode(v)
        if rng is None:
            k=int(t.argmax())
            a=int(m[k].argmax())
        else:
            k=choice(rng,(t/.75).softmax(-1))
            a=choice(rng,(m[k]/.75).softmax(-1))
            replay.append(pack)
        seq.append(str(a))
        types.append(str(k))
        cert.append(str(int(pack[0][a,k,21]>.5)))
        fall.append(str(int(pack[0][a,k,24]>.5)))
        env.step(MOVES[a])
        if not env.moved:
            raise RuntimeError(f"Illegal move {name}")
        center=env.view.window[1][1]
        stations.append(center if center in "FRB" else ".")
        old,new=sensor(v,k),sensor(env.view,k)
        changes.append("." if old is None or old<=0 or new is None else
                       "+" if new==old-1 else "-" if new>old else "=")
    moves="".join(seq)
    success=int(env.status is Status.SUCCESS)
    record=dict(name=name,family=row["family"],status=env.status.name,success=success,steps=env.steps,
                moves=moves,types="".join(types),course="".join(changes),certified="".join(cert),
                fallback="".join(fall),refuels=env.refuels,repairs=env.repairs,
                stations="".join(stations),seed=seed,
                reward=success-.0005*min(env.steps,150))
    return record,tuple(np.stack(part) for part in zip(*replay)) if replay else ()


def fixed_course(task):
    if SPLIT!="train":
        raise ValueError("Held interventions are T00-only")
    rec,path=task
    env=env_for(BANK[rec["name"]])
    trace=rec["trials"][rec["best"]]["moves"]
    net=load_net(path)
    checked=[]
    for k in (1,2):
        s=next((s for s in rec["segments"] if s["k"]==k),None)
        if s is None:
            continue
        for guard in (True,False):
            env.reset()
            for letter in trace[:s["step"]]:
                env.step(MOVES[int(letter)])
            actor=Actor(net,guard=guard)
            seq,station=[],"FR"[k-1]
            state=(env.position,env.fuel,env.health,env.steps,env.view.memory)
            import hashlib,json
            start=hashlib.sha256(json.dumps(state,separators=(",",":")).encode()).hexdigest()
            while env.status is Status.RUNNING and len(seq)<64 and env.view.window[1][1]!=station:
                _,m=actor.scores(BlindView.observe(env.view))
                a=int(m[k].argmax())
                env.step(MOVES[a])
                if not env.moved:
                    raise ValueError("Illegal held course")
                seq.append(str(a))
            checked.append(dict(kind=k,step=s["step"],guard=guard,start=start,moves="".join(seq),
                reached=env.view.window[1][1]==station,same_site=list(env.position)==s["site"],status=env.status.name))
    return dict(name=rec["name"],family=rec["family"],cases=checked)
