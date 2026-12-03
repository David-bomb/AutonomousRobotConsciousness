"""Training-map-only intervention on destination choice and the route to that destination."""
import argparse
from collections import Counter
from itertools import combinations

from common import (BANK, LABELS, RUN, BlindView, Encoder, MOVES, Status, admitted, append, env, json,
                    np, output, read, split, tensors, torch, write)
from mass_policy import Policy
from maze.grid import destination, wave
from native import warm


class KnownRoads:
    def __init__(self, grid):
        self.grid = grid
        self.fields = {}

    def commands(self, position, sites):
        width = len(self.grid[0])
        neighbors = [destination(self.grid, position, move) for move in MOVES]
        result = []
        for site in sites:
            target = (int(site % width), int(site // width))
            if target not in self.fields:
                self.fields[target] = {point: d for point, d, _ in wave(self.grid, [target])}
            d = self.fields[target]
            command = next((a for a, neighbor in enumerate(neighbors) if d.get(neighbor) == d[position]-1), None)
            if command is None:
                raise ValueError(f"no shortest first command from {position} to {target}")
            result.append(command)
        return np.asarray(result, dtype=np.int64)


def ride(model, row, labels, mode):
    scene = env(row)
    encoder = Encoder(model.source)
    known = KnownRoads(scene.level.grid) if mode[1] == "O" else None
    visits, moves = set(), []
    disagreements = 0
    sites_planted = list(zip(labels["kinds"], map(tuple, labels["sites"])))
    width = len(scene.level.grid[0])
    with torch.no_grad():
        while scene.status is Status.RUNNING:
            e = encoder.encode(BlindView.observe(scene.view))
            x, rank, public, base, sites = e
            commands = public if known is None else known.commands(scene.position, sites)
            if mode[0] == "P":
                chosen = int(model(*tensors((x, rank, commands, base))).argmax())
            target = next((p for symbol, p in sites_planted if symbol not in visits), scene.level.goal)
            slot = int(np.flatnonzero(sites == width * target[1] + target[0])[0])
            if mode[0] == "O":
                chosen = int(commands[slot])
            disagreements += int(int(rank.argmax()) != slot)
            scene.step(MOVES[chosen])
            if not scene.moved:
                raise ValueError("the issued movement was blocked")
            symbol = scene.view.window[1][1]
            if symbol in "FR":
                visits.add(symbol)
            moves.append(str(chosen))
    return dict(name=row["name"], family=row["family"], mode=mode, moves="".join(moves),
                success=int(scene.status is Status.SUCCESS), status=scene.status.name, steps=scene.steps,
                refuels=scene.refuels, repairs=scene.repairs, address_disagreements=disagreements)


def public_replay(model, row, reference):
    scene = env(row)
    actor = Policy(model)
    for raw in reference["moves"]:
        action = actor(BlindView.observe(scene.view))
        if action != MOVES[int(raw)]:
            raise ValueError("factorial PP differs from the frozen public actor")
        scene.step(action)
    assert (scene.status.name,scene.steps,scene.refuels,scene.repairs) == (
        reference["status"],reference["steps"],reference["refuels"],reference["repairs"])


def summarize(out):
    records = read(RUN/"AM-FACT-p/episodes.jsonl") + read(out/"episodes.jsonl")
    maps = {}
    for row in records:
        group = maps.setdefault(row["name"],{})
        if row["mode"] in group:
            raise ValueError("duplicated rollout")
        group[row["mode"]] = row
    modes = ("PP","OP","PO","OO")
    assert len(maps)==200 and all(set(group)==set(modes) for group in maps.values())
    contrasts={}
    for first, second in combinations(modes,2):
        contrasts[first+"-"+second]=dict(gained=[n for n,g in maps.items() if g[first]["success"]<g[second]["success"]],
                                         lost=[n for n,g in maps.items() if g[first]["success"]>g[second]["success"]])
    families={}
    for family in sorted({r["family"] for r in records}):
        members=[g for g in maps.values() if g["PP"]["family"]==family]
        s={mode:sum(g[mode]["success"] for g in members) for mode in modes}
        families[family]=dict(**s,address=s["OP"]-s["PP"],road=s["PO"]-s["PP"],
                              interaction=s["OO"]-s["OP"]-s["PO"]+s["PP"])
    write(out/"result.json",dict(maps=len(maps),families=families,contrasts=contrasts,
          scores={mode:sum(g[mode]["success"] for g in maps.values()) for mode in modes},
          stops={mode:Counter(g[mode]["status"] for g in maps.values()) for mode in modes}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=("AM-FACT-p","AM-FACT-t"))
    tag=p.parse_args().tag
    pilot=tag=="AM-FACT-p"
    torch.set_num_threads(1)
    out=output(tag)
    bank=read(admitted(BANK))
    labels={r["name"]:r for r in read(admitted(LABELS))}
    model=warm("SUM")
    assert float(model.base_mass)==0
    verified=0
    for group in split()["held"]:
        for i in (group[:1] if pilot else group[1:]):
            row=bank[i]
            for mode in ("PP","OP","PO","OO"):
                r=ride(model,row,labels[row["name"]],mode)
                append(out/"episodes.jsonl",r)
                if pilot and mode=="PP":
                    public_replay(model,row,r)
                    verified+=1
    if pilot:
        assert verified==10 and len(read(out/"episodes.jsonl"))==40
        write(out/"result.json",dict(maps=10,episodes=40,public_replays=verified))
    else:
        summarize(out)
