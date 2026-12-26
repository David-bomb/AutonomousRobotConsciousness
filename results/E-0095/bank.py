"""Подготовка только разрешённого банка. Сертификаты никогда не передаются политике."""
from collections import Counter
import random
import sys

from common import DEV, HERE, ROOT, SIZES, VAL_N, digest, lines, save, event
sys.path.insert(0,str(ROOT/"results/E-0018/data"))
sys.path.insert(0,str(ROOT/"results/E-0018/audit"))
import generate as gen
from audit_splits import shape
from maze.environment import Environment, Status
from maze.interface import Move
from maze.levels import Level

SEED = 95001

def transform(p, rotation):
    x,y = p
    for _ in range(rotation):
        x,y = -y,x
    return x,y

def points(w,h):
    return {(x,y) for x in range(w) for y in range(h)}

def simple(stage, index, rng):
    group = index % (16,16,6,4,4)[stage-1]
    required = ""
    meta = {}
    fuel = health = 100
    rot = 0
    if stage == 1:
        w,h = rng.randint(12,31),rng.randint(12,31)
        roads = points(w,h)
        dx,dy = tuple(Move)[group%8].value
        length = rng.randint(1,3) if group < 8 else rng.randint(4,8)
        dx,dy = dx*length,dy*length
        if group >= 12 and group%2 == index//16%2:
            dx = (1 if dx>0 else -1)*rng.randint(1,length-1)
        a = rng.randint(max(0,-dx),min(w-1,w-1-dx)),rng.randint(max(0,-dy),min(h-1,h-1-dy))
        b = a[0]+dx,a[1]+dy
        f,r = rng.sample(sorted(roads-{a,b}),2)
        meta["near"] = group < 8
    elif stage == 2:
        rot = group%4
        if group < 8:
            length = rng.randint(4,8) if group < 4 else rng.randint(9,17)
            roads = {(x,0) for x in range(-rng.randint(0,5),length+rng.randint(1,9))}
            a,b = (0,0),(length,0)
            f,r = rng.sample(sorted(roads-{a,b}),2)
        else:
            stem,wing = rng.randint(4,11),rng.randint(3,8)
            sign = 1 if group < 12 else -1
            roads = {(x,0) for x in range(stem+1)}|{(stem,y) for y in range(-wing,wing+1)}
            a,b = (0,0),(stem,sign*wing)
            f,r = rng.sample([(x,0) for x in range(1,stem)],2)
            meta["junction_raw"] = (stem,0)
            meta["arm_delta"] = transform((0,sign),rot)
    elif stage == 3:
        form, side = divmod(group,2)
        sign = (1,-1)[side]
        rot = (index//6 + group)%4
        w,h = rng.randint(12,21),rng.randint(11,19)
        k,y = w//2,h//2
        a,b = (k-2,y),(w-2,y)
        roads = points(w,h)
        if form == 0:
            roads -= {(k,j) for j in range(h) if sign*(j-y) <= 2}
        elif form == 1:
            gap = y+sign*rng.randint(2,4)
            roads -= {(k,j) for j in range(h) if j != gap}
        else:
            # A starts inside a three-sided pocket. Its only exit is behind A.
            roads -= {(k,j) for j in range(h) if sign*(j-y) <= 2}
            for dx in range(rng.randint(3,5)+1):
                roads.discard((k-dx,y-1))
                roads.discard((k-dx,y+1))
        f,r = rng.sample(sorted(roads-{a,b}),2)
        meta["bypass_direction"] = transform((0,sign),rot)
        meta["form"] = ("wall","gap","pocket")[form]
    else:
        length = rng.randint(15,27)
        first,second = rng.randint(2,4),rng.randint(9,12)
        s = rng.choice((-1,1))
        leg1,leg2 = rng.randint(2,4),rng.randint(2,5)
        a,b = (0,0),(length,0)
        roads = {(x,0) for x in range(-rng.randint(0,3),length+rng.randint(1,4))}
        roads |= {(first,s*j) for j in range(leg1+1)}|{(second,-s*j) for j in range(leg2+1)}
        first_sym = ("F","R","F","R")[group]
        near,far = (first,s*leg1),(second,-s*leg2)
        f,r = (near,far) if first_sym=="F" else (far,near)
        needed_first = stage == 5 or group < 2
        if needed_first:
            required = first_sym
            if first_sym=="F":
                fuel = first+leg1
            else:
                health = (first+leg1+1)//2
        if stage == 5 and group < 2:
            required += "R" if first_sym=="F" else "F"
            second_time = 2*leg1+second+leg2
            if first_sym=="F":
                health = (second_time+1)//2
            else:
                fuel = second_time
            # The direct route cannot succeed without the second service either.
            if length <= max(2*health if first_sym=="F" else fuel,second_time):
                raise gen.Retry("second service not necessary")
        rot = (index//4 + group)%4
    transformed = {transform(p,rot) for p in roads}
    xmin,ymin = min(x for x,y in transformed),min(y for x,y in transformed)
    def pos(p):
        x,y = transform(p,rot)
        return x-xmin,y-ymin
    roads = {pos(p) for p in roads}
    sites = {ch:pos(p) for ch,p in zip("ABFR",(a,b,f,r))}
    grid = gen.rows_from(max(x for x,y in roads)+1,max(y for x,y in roads)+1,roads,
                         {p:ch for ch,p in sites.items()})
    if "junction_raw" in meta:
        meta["junction"] = pos(meta.pop("junction_raw"))
    adj = gen.graph(roads)
    dist,_ = gen.distances(adj,sites["A"])
    if sites["F"] not in dist or sites["R"] not in dist:
        raise gen.Retry("unreachable service")
    meta.update(shortest=dist[sites["B"]], required=required, group=group)
    # Shortest arrival bounds hold for every trajectory, including collisions.
    # Native transition ordering permits service/finish on the depletion step.
    for symbol in required:
        deadline = fuel if symbol=="F" else health*2
        assert dist[sites["B"]] > deadline
        if len(required)==2 and symbol==required[0]:
            assert dist[sites[required[1]]] >= deadline
    path = [sites["A"]]
    for key in required+"B":
        _,pred = gen.distances(adj,path[-1])
        path.extend(gen.route(pred,sites[key])[1:])
    return dict(grid=grid,fuel=fuel,health=health),path,meta

def release():
    from hashlib import sha256
    import json
    used = {}
    excluded = set()
    sources = {}
    for bank in (DEV, ROOT/"results/E-0093/data/train.jsonl"):
        sources[str(bank.relative_to(ROOT))] = digest(bank)
        excluded.update(shape(row["grid"]) for row in lines(bank))
    data = {"train":[], "stage":[], "certificates":[]}
    exact = set()
    for split in ("stage","train"):
        for stage,limit in enumerate(VAL_N if split=="stage" else [s[-1] for s in SIZES],1):
            for i in range(limit):
                name = f"c95-{split}-s{stage}-{i+1:03}"
                rng = random.Random(f"{SEED}/{name}")
                for attempt in range(1000):
                    try:
                        if stage==6:
                            family = gen.FAMILIES[i%10]
                            row,path,length,_,needed = gen.build(family,rng.randint(1,5),rng.randint(1,5),rng,set())
                            meta = dict(group=i%10,shortest=length, generator_services=needed)
                        else:
                            row,path,meta = simple(stage,i,rng)
                            family = f"s{stage}-g{meta['group']}"
                    except gen.Retry:
                        continue
                    key = shape(row["grid"])
                    full = sha256("\n".join(row["grid"]).encode()).hexdigest()
                    if key not in excluded and used.get(key,split)==split and full not in exact:
                        break
                else:
                    raise ValueError(f"No independent map for {name}")
                used[key] = split
                exact.add(full)
                env = Environment(Level.parse("\n".join([name,f"{row['fuel']} {row['health']}",*row["grid"]])))
                assert env.view.fuel_distance is not None and env.view.repair_distance is not None
                commands = []
                for (x,y),(xx,yy) in zip(path,path[1:]):
                    move = Move((xx-x,yy-y))
                    env.step(move)
                    assert env.position==(xx,yy) and env.moved
                    commands.append(tuple(Move).index(move))
                assert env.status==Status.SUCCESS and max(len(row["grid"]),len(row["grid"][0]))<=64
                data[split].append(dict(name=name,family=family,stage=stage,geometry=key,**row,**meta))
                data["certificates"].append(dict(name=name,attempt=attempt+1,commands=commands,
                                                  refuels=env.refuels,repairs=env.repairs,status=env.status.name))
    assert len(exact)==1000
    manifest = dict(seed=SEED,inputs=sources,code=digest(HERE/"bank.py"), bank={},sizes=SIZES,stage_validation=VAL_N)
    for key,rows in data.items():
        file = HERE/"data"/(key+".jsonl")
        file.parent.mkdir(exist_ok=True)
        with file.open("x",encoding="utf-8",newline="\n") as out:
            for row in rows:
                out.write(json.dumps(row,separators=(",",":"))+"\n")
        manifest["bank"][key] = dict(sha256=digest(file),rows=len(rows))
    manifest["geometries"] = dict(Counter(used.values()))
    save(HERE/"data/manifest.json",manifest)
    event("C95-BANK","Выпуск банка","900 учебных, 100 этапных, 1000 штатных финишей по сертификатам; пересечения геометрий между частями и с проверенными банками разработки — 0.",HERE/"data/manifest.json")

if __name__=="__main__":
    release()
