import argparse
from collections import Counter
import hashlib
import json
from time import perf_counter
from common89 import BANK, E41, LABELS, RUN, admitted, append, env, output, read, save, sha, split
import numpy as np
import torch
from maze.environment import Status
from maze.grid import destination
from policy import BlindView, MOVES
from roads89 import Model, RoadEncoder, proposal, public_moves
from routes85 import oracle_field


def build():
    model = Model()
    model.service.load_state_dict(torch.load(admitted(E41),map_location="cpu",weights_only=True))
    return model.eval()


class Labels:
    def __init__(self,grid,goal):
        self.grid = grid
        self.goal = goal
        self.fields = {}

    def prices(self,pos,sites):
        w = len(self.grid[0])
        neighbors = [destination(self.grid,pos,move) for move in MOVES]
        result = np.full((len(sites),8),-1,np.int8)
        reasons = []
        for i,k in enumerate(sites):
            target = int(k%w),int(k//w)
            if target == pos:
                reasons.append("at-address")
                continue
            if target not in self.fields:
                self.fields[target] = oracle_field(self.grid,target,self.goal)
            field = self.fields[target]
            if pos not in field:
                reasons.append("unreachable-before-goal")
                continue
            reasons.append("reachable")
            for a,q in enumerate(neighbors):
                if q is not None and q!=pos and q in field:
                    result[i,a] = 1+field[q]-field[pos]
            if result[i].min() < -1 or result[i].max()>2 or not (result[i]==0).any():
                raise ValueError(f"invalid shortest move costs {pos} {target} {result[i]}")
        return result,reasons


def use_teacher(name,step,quarter):
    digest = hashlib.sha256(f"89002/{name}/{step}".encode()).digest()
    return int.from_bytes(digest[:8],"big") < quarter*(2**62)


def raw_view(v):
    return dict(memory=v.memory,window=v.window,position=v.position,dx=v.dx,dy=v.dy,
                fuel_distance=v.fuel_distance,repair_distance=v.repair_distance,
                last_move=v.last_move.name if v.last_move is not None else None,moved=v.moved)


def ride(row,witness,arm,quarter,encoder,teacher):
    scene = env(row)
    tape,views,origins = [],[],[]
    while scene.status is Status.RUNNING:
        v = BlindView.observe(scene.view)
        views.append(v)
        tick = len(tape)
        if arm=="W":
            if tick+1>=len(witness) or tuple(witness[tick])!=v.position:
                raise ValueError("witness and native position differ")
            px,py = v.position
            tx,ty = witness[tick+1]
            a = next(i for i,m in enumerate(MOVES) if m.value==(tx-px,ty-py))
            kind = "W"
        else:
            _,rank,p,base,sites = encoder.service.encode(v)
            p,legal,finish = public_moves(v,p)
            weights = torch.from_numpy(rank).softmax(-1).numpy()
            kind = "O" if use_teacher(row["name"],tick,quarter) else "P"
            chosen = p
            if kind=="O":
                c,_ = teacher.prices(v.position,sites)
                chosen = np.where((c==0).any(1),(c==0).argmax(1),p)
            _,prior = proposal(p,base,weights,legal,finish,chosen)
            a = int(prior.argmax())
        scene.step(MOVES[a])
        tape.append(str(a))
        origins.append(kind)
        if not scene.moved:
            raise ValueError("blocked physical command on admissible map")
    if arm=="W" and (len(tape)+1!=len(witness) or scene.status is not Status.SUCCESS):
        raise ValueError("witness did not reach B")
    record = dict(arm=arm,moves="".join(tape),origins="".join(origins),quarter=quarter,
                  steps=scene.steps,status=scene.status.name,refuels=scene.refuels,repairs=scene.repairs,
                  unique=len(set(views)),steps_to_success=scene.steps if scene.status is Status.SUCCESS else None)
    return views,record


def collect_map(i,row,path,role,k,model,out):
    encoder = RoadEncoder(model.service)
    scene = env(row)
    teacher = Labels(scene.level.grid,scene.level.goal)
    raw,arrays = {},{}
    for arm in ("W","L"):
        rate = k%4 if role=="fit" and arm=="L" else 0
        views,episode = ride(row,path,arm,rate,encoder,teacher)
        points = np.rint(np.linspace(0,len(views)-1,4)).astype(int)
        records,features,prices,slots = [],[],[],[]
        skips = Counter()
        for j,t in enumerate(points):
            v = views[t]
            x,p,base,sites,weights,legal,finish = encoder.encode(v)
            price,reasons = teacher.prices(v.position,sites)
            assert not (price[:,~legal]>=0).any()
            skips.update(reasons)
            width = len(v.memory[0])
            active = set(map(int,sites))
            excluded = []
            for y,line in enumerate(v.memory):
                for xcoord,kind in enumerate(line):
                    target = y*width+xcoord
                    if kind in "FR" and target not in active:
                        reason = "at-address" if (xcoord,y)==v.position else "unavailable-type"
                        excluded.append(dict(site=target,kind=kind,reason=reason))
            records.append(dict(step=int(t),view=raw_view(v),sites=sites.tolist(),public=p.tolist(),base=int(base),
                                weights=weights.tolist(),legal=legal.tolist(),finish=finish,reasons=reasons))
            records[-1]["excluded"]=excluded
            features.extend(x)
            prices.extend(price)
            slots.extend([j]*len(sites))
        arrays.update({arm+"_x":np.asarray(features,np.float32),arm+"_price":np.asarray(prices,np.int8),
                       arm+"_slot":np.asarray(slots,np.uint8)})
        raw[arm] = dict(episode=episode,frames=records,distinct_frames=len({views[t] for t in points}),
                        reasons=dict(skips))
    data = out/f"map-{i:04d}.npz"
    trace = out/f"map-{i:04d}.json"
    np.savez_compressed(data,**arrays)
    save(trace,dict(name=row["name"],family=row["family"],index=i,role=role,**raw))
    encoder.encode.cache_clear()
    encoder.service.encode.cache_clear()
    encoder.service.old.guard.inputs.cache_clear()
    return dict(i=i,name=row["name"],family=row["family"],role=role,data=data.name,trace=trace.name,
                sha=sha(data),trace_sha=sha(trace))


def collect(tag,family=None):
    pilot = tag=="LR01p"
    if pilot==bool(family):
        raise ValueError("continuation runs require their registered family")
    out = output(tag if pilot else tag+"-"+family)
    if not pilot:
        assert json.loads((RUN/"LR01p/result.json").read_bytes())["maps"]==20
    data = read(admitted(BANK))
    witness = {m["name"]:m["path"] for m in read(admitted(LABELS))}
    model = build()
    before = perf_counter()
    groups = split()
    total = 0
    for role in (("fit",) if pilot else ("fit","tune","held")):
        for fam,items in groups[role].items():
            if family and fam!=family:
                continue
            for k,i in enumerate(items):
                if role=="fit" and ((k<2)!=pilot):
                    continue
                row = data[i]
                result = collect_map(i,row,witness[row["name"]],role,k,model,out)
                append(out/"index.jsonl",result)
                total+=1
    save(out/"result.json",dict(maps=total,index=sha(out/"index.jsonl"),seconds=perf_counter()-before))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag",choices=("LR01p","LR01t"))
    p.add_argument("--family",choices=("baffles","caverns","chambers","estuaries","hubs","islands",
                                       "mazes","rings","terraces","trees"))
    args = p.parse_args()
    torch.set_num_threads(1)
    collect(args.tag,args.family)
