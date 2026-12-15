"""Verify E49 paired episodes, registered RNG draws and first update on the fixed panel."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch

from check_archive import RESULTS, EXP, check, rows, read, digest
from verify_e49 import BlindView, Environment, Level, MOVES, machines, static_features
from landmarks import Selector

run = EXP / "runs"
t01 = RESULTS / "E-0020/train-t01/train.jsonl"
teacher = RESULTS / "E-0042/runs/S01/singles.jsonl"
assert digest(t01) == "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
assert digest(teacher) == "e079c9dd2ccf670aa8a65499db43d480b8637314e0ba96fd86883c136493bee0"
excluded = {r["name"] for r in rows(teacher)}
maps = {r["name"]:r for r in rows(t01) if r["name"] not in excluded}
families = sorted({r["family"] for r in maps.values()})
groups = [[r["name"] for r in maps.values() if r["family"] == f] for f in families]
assert [len(g) for g in groups] == [760] * 10
rng = np.random.default_rng(49003)
torch.set_num_threads(1)
warm = run / "G-SCREEN/frozen.pt"
assert digest(warm) == "82db5266d1ffe76bdfeb9579a3430e2a356e1079b09e7beac827c99199833854"
before = Selector(70).eval()
after = Selector(70).eval()
before.load_state_dict(torch.load(warm,map_location="cpu",weights_only=True))
after.load_state_dict(torch.load(run/"G01p/resume.pt",map_location="cpu",weights_only=True)["net"])
records = []
updates = []
pins = {"T01":digest(t01), "S01":digest(teacher), "warm":digest(warm), "pilot":digest(run/"G01p/resume.pt")}
for phase in ("G01p","G01t"):
    for file,target in (("train.jsonl",records),("updates.jsonl",updates)):
        p = run / phase / file
        target.extend(rows(p))
        pins[f"{phase}/{file}"] = digest(p)
assert len(records) == 640 and [u["update"] for u in updates] == list(range(1,65))
panels, actions = [], []
n_commands = wins = losses = 0
names = set()
with torch.inference_mode():
    for batch in range(64):
        expected = [g[rng.integers(len(g))] for g in groups]
        cut = records[10*batch:10*batch+10]
        for ix,(name,record) in enumerate(zip(expected,cut)):
            case = maps[name]
            noise = rng.gumbel(size=4)
            assert np.array_equal(record["noise"],noise)
            assert record["update"] == batch+1
            sampled,control = record["sampled"],record["control"]
            for row in (sampled,control):
                assert row["name"] == name and row["family"] == case["family"]
                assert row["choices"] == str(row["expert"])*row["steps"] and len(row["moves"]) == row["steps"]
                assert not check(case,row)
                assert abs(row["reward"]-(row["success"]-.001*min(row["steps"],150))) < 1e-10
                n_commands += row["steps"]
            names.add(name)
            wins += sampled["success"] > control["success"]
            losses += sampled["success"] < control["success"]
            assert abs(record["advantage"]-(sampled["reward"]-control["reward"])) < 1e-10
            assert np.isclose(record["advantage"],updates[batch]["advantages"][ix])
            assert sampled["expert"] == updates[batch]["chosen"][ix]
            if batch == 0:
                level = Level.parse("\n".join([name,f"{case['fuel']} {case['health']}",*case["grid"]]))
                v = BlindView.observe(Environment(level).view)
                x = torch.from_numpy(static_features(v))
                proposals = [MOVES.index(factory(net)(v)) for factory,net in machines()]
                assert record["initial_actions"] == proposals
                assert (before(x)/.7+torch.as_tensor(noise,dtype=torch.float32)).argmax().item() == sampled["expert"]
                assert before(x).argmax().item() == control["expert"]
                panels.append(x); actions.append(proposals)
    x = torch.stack(panels)
    p = (before(x)/.7).softmax(-1)
    q = (after(x)/.7).softmax(-1)
    def physical(prob):
        return torch.zeros(len(prob),8).scatter_add_(1,torch.tensor(actions),prob)
    first = dict(weights=max((a-b).abs().max().item() for a,b in zip(before.parameters(),after.parameters())),
                 experts=(p-q).abs().max().item(), physical=(physical(p)-physical(q)).abs().max().item())
    for k,v in first.items():
        assert abs(v-updates[0][k]) < 2e-6
report = dict(pairs=len(records),unique_maps=len(names),terminal_episodes=2*len(records),commands=n_commands,
              wins=wins,losses=losses,first_delta=first,first_disagreement_rows=sum(len(set(a))>1 for a in actions),
              files=pins,script=digest(Path(__file__)))
out=Path(__file__).with_name("e49-rl-audit.json")
with out.open("x",encoding="utf-8") as f:
    json.dump(report,f,indent=2)
print({k:v for k,v in report.items() if k not in ("files","script")})
