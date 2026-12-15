"""Контролируемые обучения E-0098, штатная среда и отдельный банк для диагностики."""
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
E96 = RESULTS/"E-0096"
E97 = RESULTS/"E-0097"
sys.path.insert(0,str(E96))
from historical_replay import activate, reference, seed_revision

# E-0100+ import the reward through run -> probe -> study. They use modern E-0095.
entry = Path(getattr(sys.modules["__main__"], "__file__", "")).resolve()
if "open_stage" not in sys.modules and entry != RESULTS/"E-0100/open_stage.py":
    activate()
sys.path.insert(0,str(E97))
import log_sarsa as previous
from log_sarsa import trainer, LogRide
from common import JOURNAL, digest, lines, read, save
from maze.interface import Move
from series import freeze
import learning
import torch

CONFIG = dict(method="sarsa",lr=.0003,batch=48,epsilon=[.5,.1])
ARMS = (("finish-only",95002),("excess-v1",95003),("log-v1",95003))
BLOCKS = ((1,16),(2,16),(2,32),(2,80))
DIRECTIONS = tuple(Move)


def event(label, message, artifact):
    row=f"| {label} | {message} [Данные](../../results/E-0098/{artifact.relative_to(HERE).as_posix()}) |"
    text=JOURNAL.read_text(encoding="utf-8")
    if row not in text.splitlines():
        header="\n## Логарифмический штраф E-0097\n"
        before,after=text.split(header,1)
        tmp=JOURNAL.with_suffix(".c98.tmp")
        tmp.write_text(before.rstrip()+"\n"+row+"\n"+header+after,encoding="utf-8")
        tmp.replace(JOURNAL)


class StudyRide(LogRide):
    def step(self,action):
        reward,done=super().step(action)
        if self.reward_name=="finish-only" and reward:
            self.cost=0.
            self.total=reward=1.
        return reward,done


def make_fields():
    rng=random.Random(98001)
    rows=[]
    offsets=((2,0),(3,0),(2,2),(3,3),(1,2),(2,1),(3,1),(1,3))
    for template,(dx,dy) in enumerate(offsets):
        w,h=(11,18) if template%2==0 else (15,18)
        anchors={"corner":(0,0),"edge":(rng.randint(2,w-dx-3),0),
                 "inside":(rng.randint(2,w-dx-3),rng.randint(2,h-dy-3))}
        occupied=set(anchors.values()) | {(x+dx,y+dy) for x,y in anchors.values()}
        stations=rng.sample([(x,y) for x in range(w) for y in range(h) if (x,y) not in occupied],2)
        for location,(ax,ay) in anchors.items():
            grid=[list("."*w) for _ in range(h)]
            for symbol,(x,y) in zip("ABFR",[(ax,ay),(ax+dx,ay+dy),*stations]):
                grid[y][x]=symbol
            for turn in range(4):
                name=f"c98-diag-{location}-{template}-{turn}"
                rows.append(dict(name=name,family="open",stage=1,tier=2,group=template,shortest=max(dx,dy),
                                 fuel=100,health=100,grid=["".join(row) for row in grid],location=location,
                                 geometry=f"{w}x{h}",template=template,rotation=turn))
                grid=[list(column) for column in zip(*reversed(grid))]
    assert len({tuple(r["grid"]) for r in rows})==96
    return rows


def replay_plan(folder):
    fix=seed_revision()
    if digest(folder/"replay-revision.json")!=fix["revisions"][folder.name]:
        raise ValueError("Unregistered predecessor of the seed correction")
    revision=read(folder/"replay-revision.json")
    original=folder/"registration.json"
    if digest(original)!=revision["registration"] or digest(E96/"replay-revision.json")!=revision["upstream"]:
        raise ValueError(f"{folder.name}: historical registration changed")
    ref=reference(E96)
    if trainer.replay_sources()!=ref["sources"] or digest(Path(previous.__file__))!=reference(E97)["source"]:
        raise ValueError("Wrong historical SARSA modules. Use a fresh replay process.")
    for path,key in ((E96/"train.jsonl","train"),(E96/"stage.jsonl","stage"),
                     (RESULTS/"E-0095/data/stage.jsonl","transfer_bank")):
        if digest(path)!=ref[key]:
            raise ValueError(f"Unregistered map bank: {path}")
    if digest(Path(__file__))!=fix["study"]:
        raise ValueError("Unregistered E-0098 driver")
    expected=read(original)
    if folder==HERE:
        expected["code"]=fix["study"]
    else:
        if digest(HERE/"replay-revision.json")!=revision["parent"]:
            raise ValueError("E-0098 replay revision changed")
        expected["sources"].update({"run.py":revision["run"], "compare.py":ref["sources"]["compare.py"]})
    return expected


def prepare():
    expected=replay_plan(HERE)
    rows=make_fields()
    shapes={(len(r["grid"]),len(r["grid"][0])) for r in rows}
    for source in (E96/"train.jsonl",E96/"stage.jsonl",RESULTS/"E-0095/data/train.jsonl",RESULTS/"E-0095/data/stage.jsonl"):
        for r in lines(source):
            g=r["grid"]
            if all("#" not in row for row in g):
                assert (len(g),len(g[0])) not in shapes
    path=HERE/"diagnostic-fields.json"
    if read(path)!=rows or not torch.cuda.is_available():
        raise ValueError("E-0098 requires the original diagnostic fields and CUDA")
    manifest=dict(code=digest(Path(__file__)),reference=digest(E96/"registration.json"),
                  fields=digest(path),new_arms=ARMS,blocks=BLOCKS,config=CONFIG,budget=trainer.BUDGET,
                  torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    if expected!=json.loads(json.dumps(manifest)):
        raise ValueError("E-0098 replay differs from its registration")


def run_arm(name,seed):
    root=HERE/f"{name}-{seed}"
    root.mkdir(exist_ok=True)
    with patch.object(learning,"SEED",seed), patch.multiple(trainer,OpenRide=StudyRide,event=event):
        learner=learning.Learner(CONFIG.copy())
        assert next(learner.net.parameters()).is_cuda
        initial=root/"initial.pt"
        if not initial.exists():
            freeze(learner.net,initial)
        if seed==95002:
            assert digest(initial)==read(E97/"registration.json")["common_initial"]
        elif name=="log-v1":
            assert digest(initial)==digest(HERE/"excess-v1-95003/initial.pt")
        train=lines(E96/"train.jsonl")
        stage=lines(E96/"stage.jsonl")
        first=[r for r in train if r["tier"]==1][:16]
        stats=[]
        for tier,n in BLOCKS:
            selected=[r for r in train if r["tier"]==tier][:n]
            i=(16,32,80).index(n)
            label=f"C98-{name}-{seed}-P{tier}-N{n}"
            block=root/f"p{tier}-n{n}"
            trainer.train(learner,selected,first if tier==2 else [],tier,i,block,name,label,
                          model_seed=seed,deck_seed=trainer.deck_seed_for(tier,i))
            v=trainer.evaluate(learner,[r for r in stage if r["tier"]==tier],name,block/"stage",label)
            stats.append(dict(tier=tier,n=n,finishes=v["successes"],qualified=v["qualified"]))
        result=dict(seed=seed,reward=name,initial=digest(initial),stages=stats,
                    weights=str((block/"weights.pt").relative_to(HERE).as_posix()),commands=learner.commands,
                    updates=learner.updates)
        save(root/"result.json",result)
        print(name,seed,result,flush=True)


if __name__=="__main__":
    prepare()
    if sys.argv[1:]==["--check"]:
        print("E-0098 replay inputs verified")
        sys.exit(0)
    if sys.argv[1:]:
        sys.exit("Expected no arguments or --check")
    # Sanity-check the binary return on a one-command finish and on depletion.
    sample=lines(E96/"train.jsonl")[0]
    ride=StudyRide(sample,"finish-only")
    move=Move((ride.view().dx,ride.view().dy))
    result=ride.step(DIRECTIONS.index(move))
    assert result==(1.,True) and ride.record()["actual_return"]==1.
    synthetic=dict(sample,name="c98-qa-empty",grid=["ABFR","...."],fuel=1)
    ride=StudyRide(synthetic,"finish-only")
    result=ride.step(0)
    assert result==(0.,True) and ride.record()["status"]=="EMPTY"
    for name,seed in ARMS:
        run_arm(name,seed)
