"""Prospective, map-disjoint cross of independently frozen early and late policies."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from collections import Counter
from contextlib import contextmanager
import json
import msvcrt
import torch
from combination_policy import load
from early_trials import physical
from renewable_train import HERE, PROJECT, Environment, Status, data, digest, moves, save

OUT=HERE/"combination-search"
PLAN=HERE/"joint_selection_plan.json"
fork=import_module("results.E-0016.sequence.branches").fork


REGISTRATION=HERE/"combination_registration.json"
ACTIVE=OUT/"lock-v2.json"


def build_models():
    plan=data.read(PLAN)
    sources=plan["early_families_in_order"]
    late_path=HERE/"departure-search/model.pt"
    assert digest(late_path)==data.read(late_path.with_name("frozen.json"))["model_sha256"]
    late=torch.load(late_path,weights_only=True,map_location="cpu")
    dirs=[];hashes={}
    for i,name in enumerate(sources):
        path=HERE/name/"model.pt"
        assert digest(path)==data.read(path.with_name("frozen.json"))["model_sha256"]
        p=torch.load(path,weights_only=True,map_location="cpu")
        for k in ("early","cautious_state"):
            assert all(torch.equal(v,late[k][j]) for j,v in p[k].items())
        for k in ("base","safety"):
            assert all(torch.equal(v,late["late"][k][j]) for j,v in p["late"][k].items())
        for k in ("linear","tables"):assert torch.equal(p["late"][k],late["late"][k])
        for j in range(2):
            code=f"e{i}l{j}"
            dest=OUT/code;dest.mkdir(exist_ok=True)
            model=dest/"model.pt"
            if not model.exists():
                pack=dict(p,format="combined-departure-1",early_format=p["format"],use_departure=bool(j),
                          departure_samples=late["departure_samples"],departure=late["departure"])
                temp=model.with_suffix(".tmp");torch.save(pack,temp);temp.replace(model)
            hashes[code]=dict(model_sha256=digest(model),early=name,early_sha256=digest(path),
                              late=plan["late_families_in_order"][j],departure_source_sha256=digest(late_path))
            dirs.append(code)
    return dict(policies=hashes,order=dirs)


def require(condition,message):
    if not condition:raise ValueError(message)


def dependency_digest(path):
    # Historical Python source hashes use LF, including on CRLF checkouts.
    if path.suffix==".py":return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return digest(path)


def registration():
    spec=data.read(REGISTRATION)
    require(type(spec["health_period"]) is int and spec["health_period"]==1,
            "RL80 requires the registered one-step health decay")
    require(digest(PLAN)==spec["historical_plan_sha256"] and digest(OUT/"banks.json")==spec["banks_sha256"],
            "The selection plan or bank receipt has changed")
    for name,signature in spec["policy_implementation"].items():
        require(digest(HERE/name)==signature,f"Changed registered policy component {name}")
    for name,signature in spec["physics_and_controller_dependencies"].items():
        require(dependency_digest(PROJECT/name)==signature,f"Changed registered simulator or shared policy component: {name}")
    return spec


def bank_groups():
    plan=data.read(PLAN);banks=data.read(OUT/"banks.json")
    require(banks["rule_sha256"]==digest(PLAN),"Banks were made under another plan")
    groups=[];names=set();geometries=set()
    for seed in plan["seeds"]:
        path=OUT/f"{seed}.jsonl";item=banks["seeds"][str(seed)]
        require(digest(path)==item["sha256"],f"Changed bank {seed}")
        rows=data.rows(path)
        require(len(rows)==plan["episodes_per_seed"] and Counter(r["tier"] for r in rows)==item["tiers"],f"Invalid bank {seed}")
        for r in rows:
            require(r["name"] not in names and r["geometry"] not in geometries,"Duplicate map across banks")
            names.add(r["name"]);geometries.add(r["geometry"])
        groups.append(rows)
    return groups


def freeze(*,persist=True):
    if not __debug__:raise RuntimeError("RL80 validation requires normal Python without -O")
    spec=registration();groups=bank_groups()
    original=OUT/"lock.json"
    if original.exists():
        require(digest(original)==spec["legacy_lock_sha256"],"Unknown historical policy lock")
        archive=data.read(original)
        require(archive["plan_sha256"]==digest(PLAN) and archive["banks_sha256"]==spec["banks_sha256"],"Invalid historical registration")
        source=archive
    elif ACTIVE.is_file():
        source=data.read(ACTIVE)
    else:
        require(persist and not any((OUT/"rows").glob("*.json")),"Missing registration for existing rows")
        source=build_models()
    codes=source["order"];policies=source["policies"]
    require(codes==[f"e{i}l{j}" for i in range(4) for j in range(2)] and set(policies)==set(codes),"Invalid combination menu")
    for code in codes:
        info=policies[code]
        require(digest(OUT/code/"model.pt")==info["model_sha256"]==spec["registered_models"][code],f"Changed candidate {code}")
        require(digest(HERE/info["early"]/"model.pt")==info["early_sha256"] and
                digest(HERE/"departure-search/model.pt")==info["departure_source_sha256"],f"Changed source weights {code}")
    runtime={name:digest(HERE/name) for name in ("combination_trials.py","combination_serial.py","early_trials.py","renewable_train.py")}
    lock=dict(order=codes,policies=policies,health_period=spec["health_period"],registration=digest(REGISTRATION),
              plan_sha256=digest(PLAN),banks_sha256=digest(OUT/"banks.json"),runtime=runtime)
    if ACTIVE.exists():require(data.read(ACTIVE)==lock,"Changed runtime, policies or physics since lock-v2")
    key=sha256(json.dumps(lock,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    available={r["name"]+".json":r for group in groups for r in group}
    for path in (OUT/"rows").glob("*.json"):
        require(path.name in available,f"Unregistered result {path.name}")
        checked_row(path,available[path.name],lock,key,spec)
    if persist:save(ACTIVE,lock)
    return lock,key,spec,groups


def checked_row(path,row,lock,key,spec):
    rec=data.read(path)
    require((rec.get("map"),rec.get("tier"),rec.get("geometry"))==(row["name"],row["tier"],row["geometry"]),
            f"Wrong map or tier: {path.name}")
    if rec.get("lock")==spec["legacy_lock_sha256"]:
        require(lock["health_period"]==1 and "health_period" not in rec and
                spec["legacy_rows"].get(path.name)==digest(path),f"Unknown or modified legacy result: {path.name}")
    else:
        require(rec.get("lock")==key and type(rec.get("health_period")) is int and rec["health_period"]==lock["health_period"],
                f"Wrong registration or health period: {path.name}")
    require(set(rec["results"])==set(lock["order"]),f"Incomplete combination results: {path.name}")
    for res in rec["results"].values():
        require(res["outcome"] in ("SUCCESS","BROKEN","EMPTY","LIMIT","exact_cycle") and type(res["gate"]) is bool and
                all(type(res[k]) is int and res[k]>=0 for k in ("prefix","suffix")) and
                all(len(res[k])==64 and set(res[k])<=set("0123456789abcdef") for k in ("prefix_sha256","suffix_chain_sha256")),
                f"Invalid episode: {path.name}")
    return rec


def initialize():
    global combinations,active,locks,protocol
    torch.set_num_threads(1)
    active,locks,protocol,_=freeze(persist=False)
    combinations={name:load((OUT/name/"model.pt").read_bytes()) for name in active["order"]}


def finish(env,old,net,values,actions):
    trail=[];seen=set()
    while env.status==Status.RUNNING:
        v=env.view;key=v,old
        assert net.early.route(v,net.early.cfg)
        mark=key,env.limit-env.steps
        if mark in values:
            outcome,n,token=values[mark];break
        if key in seen:
            outcome,n,token="exact_cycle",0,sha256(b"exact_cycle").digest();break
        seen.add(key)
        if key not in actions:
            net.previous=old
            actions[key]=moves.index(net.choose(v))
        a=actions[key];trail.append((mark,a));old=v.fuel_distance,v.repair_distance
        env.step(moves[a])
    else:
        outcome,n=env.status.name,0
        token=sha256(outcome.encode()).digest()
    for mark,a in reversed(trail):
        n+=1;token=sha256(bytes([a])+token).digest();values[mark]=outcome,n,token
    return outcome,n,token.hex()


def score(row):
    dest=OUT/"rows"/(row["name"]+".json")
    if dest.exists():
        return checked_row(dest,row,active,locks,protocol)
    result=measure(row)
    save(dest,result)
    return result


def measure(row):
    values=[{},{}];actions=[{},{}];measurements={}
    for i in range(4):
        controller=combinations[f"e{i}l0"].early
        env=Environment(data.level(row),health_period=active["health_period"]);past=(None,None);visited=set();prefix=bytearray()
        while env.status==Status.RUNNING and not controller.route(env.view,controller.cfg):
            v=env.view;k=v,past
            if k in visited:break
            visited.add(k)
            chosen=int(controller.early_scores(v,past).argmax())
            prefix.append(chosen);past=v.fuel_distance,v.repair_distance
            env.step(moves[chosen])
        gate=env.status==Status.RUNNING and controller.route(env.view,controller.cfg)
        for j in range(2):
            name=f"e{i}l{j}"
            if gate:
                # A zero return-selected departure head takes precisely the common joint400 branch.
                key=j if combinations[name].late is not None else 0
                outcome,n,token=finish(fork(env),past,combinations[name],values[key],actions[key])
            else:
                outcome=env.status.name if env.status!=Status.RUNNING else "exact_cycle"
                n=0;token=sha256(outcome.encode()).hexdigest()
            measurements[name]=dict(outcome=outcome,gate=gate,prefix=len(prefix),suffix=n,
                                    prefix_sha256=sha256(prefix).hexdigest(),suffix_chain_sha256=token)
    return dict(map=row["name"],tier=row["tier"],geometry=row["geometry"],lock=locks,
                health_period=active["health_period"],results=measurements)


def check_episode(row,blob,expected,period):
    env=Environment(data.level(row),health_period=period)
    controller=load(blob);commands=bytearray();cache={}
    while env.status==Status.RUNNING:
        action=controller.choose(env.view,cache)
        commands.append(moves.index(action));env.step(action)
    n=expected["prefix"];end=n+expected["suffix"];outcome=expected["outcome"]
    require(n<=end<=env.steps and sha256(commands[:n]).hexdigest()==expected["prefix_sha256"],f"Prefix replay: {row['name']}")
    if outcome=="exact_cycle":
        require(env.status==Status.LIMIT,f"Claimed cycle does not persist: {row['name']}")
    else:
        require((env.status.name,env.steps)==(outcome,end),f"Physical replay: {row['name']}")
    token=sha256(outcome.encode()).digest()
    for action in reversed(commands[n:end]):token=sha256(bytes([action])+token).digest()
    require(token.hex()==expected["suffix_chain_sha256"],f"Suffix replay: {row['name']}")
    return dict(map=row["name"],outcome=env.status.name,steps=env.steps)


def finalize():
    lock,key,spec,groups=freeze(persist=False);codes=lock["order"];period=lock["health_period"]
    episodes=[[checked_row(OUT/"rows"/(row["name"]+".json"),row,lock,key,spec) for row in group] for group in groups]
    table={}
    for order,code in enumerate(codes):
        wins=[[r for r in group if r["results"][code]["outcome"]=="SUCCESS"] for group in episodes]
        counts=list(map(len,wins));h4=sum(r["tier"]=="H4" for group in wins for r in group)
        table[code]=dict(counts=counts,h4=h4,ranking=[min(counts),sum(counts),h4,-order])
    winner=max(codes,key=lambda name:table[name]["ranking"]);path=OUT/winner/"model.pt";blob=path.read_bytes()
    signature=sha256(blob).hexdigest();require(signature==lock["policies"][winner]["model_sha256"],"Changed winner bytes")
    checks=[]
    for group,records in zip(groups,episodes,strict=True):
        for tier in ("H1","H2","H3","H4"):
            i=next(i for i,r in enumerate(group) if r["tier"]==tier)
            checks.append(check_episode(group[i],blob,records[i]["results"][winner],period))
    # All results and ordinary winner replays passed before creating publishable artifacts.
    receipt=dict(winner=winner,record=table,model_sha256=signature,lock_sha256=digest(ACTIVE),registration=key,health_period=period)
    model=OUT/"model.pt";frozen=OUT/"frozen.json"
    if model.exists():require(digest(model)==signature,"Different winner already present")
    if frozen.exists():require(data.read(frozen)==receipt,"Different frozen decision already present")
    save(OUT/"replay.json",dict(checks=checks,model_sha256=signature,lock_sha256=digest(ACTIVE),registration=key,health_period=period))
    if not model.exists():
        tmp=model.with_suffix(".tmp");tmp.write_bytes(blob);tmp.replace(model)
    save(frozen,receipt)
    for tag,ablate in (("dev",False),("ablated",True)):
        physical(OUT,tag,load(blob,ablate),health_period=period,registration=key)


@contextmanager
def exclusive_run():
    with (OUT/".combination-run.lock").open("a+b") as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def run(*,parallel):
    with exclusive_run():
        _,_,_,groups=freeze();(OUT/"rows").mkdir(exist_ok=True)
        maps=[r for pair in zip(*groups,strict=True) for r in pair]
        if parallel:
            with ProcessPoolExecutor(max_workers=2,initializer=initialize) as executor:
                for i,_ in enumerate(executor.map(score,maps),1):
                    if i%25==0:print(i,"paired maps",flush=True)
        else:
            initialize()
            for i,row in enumerate(maps,1):
                score(row)
                if i%20==0:print(i,"paired maps",flush=True)
        finalize()


def main():run(parallel=True)


if __name__=="__main__":main()
