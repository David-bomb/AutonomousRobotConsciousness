"""Cross-check the training scorer against direct deployment using synthetic inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import torch

import train

GRID = [
    "#########",
    "#A..R.F.#",
    "#.###.#.#",
    "#F..R..B#",
    "#########",
]

def validate(which, archived, options, field, cls):
    row = dict(name="smoke",tier="synthetic",geometry="synthetic",fuel=7,health=4,grid=GRID)
    state = train.load_pt(archived)
    with TemporaryDirectory() as directory:
        previous = train.HERE
        try:
            train.HERE = Path(directory)
            out = train.HERE/"records"/(which+"-check")
            out.mkdir(parents=True)
            train.init_worker(which+"-check",state)
            train.terminal_row((row,which+"-check",options,"synthetic"))
            scored = json.loads((out/"smoke.json").read_bytes())["trials"]
        finally:
            train.HERE = previous
    for opt, record in zip(options,scored,strict=True):
        policy = cls(dict(state,**{field:torch.from_numpy(opt)}))
        env = train.Environment(train.data.level(row),health_period=2)
        actions = bytearray()
        while env.status==train.Status.RUNNING:
            choice = policy.choose(env.view)
            actions.append(train.MOVES.index(choice))
            env.step(choice)
        assert record==dict(outcome=env.status.name,steps=env.steps,repairs=env.repairs,refuels=env.refuels,
                            actions_sha256=train.sha256(actions).hexdigest())
    return len(options)

class BranchFixture:
    cfg = None

    def route(self, view, cfg):
        return False

    def early_parts(self, view, previous):
        base = np.zeros(8)
        base[train.MOVES.index(train.Move.EAST)] = 1
        fields=np.zeros((8,1))
        if view.last_move is None:
            fields[train.MOVES.index(train.Move.SOUTH),0] = 2
        return base,fields

def test_split():
    row=dict(name="fork",tier="synthetic",geometry="fork",grid=GRID,fuel=7,health=4)
    options=np.array([[0.],[1.],[.75]])
    fixture=BranchFixture()
    with TemporaryDirectory() as directory:
        old=train.HERE
        try:
            train.HERE=Path(directory)
            folder=train.HERE/"records/tree-check"
            folder.mkdir(parents=True)
            train.NET=fixture
            train.terminal_row((row,"tree-check",options,"fork"))
            records=json.loads((folder/"fork.json").read_bytes())["trials"]
        finally:
            train.HERE=old
    assert len({r["actions_sha256"] for r in records})==2
    for coeff,record in zip(options,records,strict=True):
        env=train.Environment(train.data.level(row),health_period=2)
        past=None,None
        actions=bytearray()
        while env.status==train.Status.RUNNING:
            v=env.view
            base,fields=fixture.early_parts(v,past)
            a=int((base+fields@coeff).argmax())
            actions.append(a)
            env.step(train.MOVES[a])
            past=v.fuel_distance,v.repair_distance
        assert (train.sha256(actions).hexdigest(),env.status.name,env.steps,env.repairs,env.refuels)==(
            record["actions_sha256"],record["outcome"],record["steps"],record["repairs"],record["refuels"])

if __name__=="__main__":
    test_split()
    two = np.vstack((np.zeros(7),np.arange(7)))
    a=validate("tree", train.ARCHIVE/"tree-search/model.pt",two,"residual",train.TreeNet)
    two = np.vstack((np.zeros(12),np.linspace(0,1,12)))
    b=validate("morph", train.ARCHIVE/"protected-search/learned/model.pt",two,"morph",train.Protected)
    print("Identical action hashes, outcomes, steps, refuels and repairs for",a+b+3,"synthetic trips (including a forced split).")
