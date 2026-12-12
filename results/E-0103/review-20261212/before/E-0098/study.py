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


def prepare():
    ref=read(E96/"registration.json")
    for name in ("train","stage"):
        assert digest(E96/f"{name}.jsonl")==ref[name]
    assert digest(RESULTS/"E-0095/data/stage.jsonl")==ref["transfer_bank"]
    assert digest(E97/"log_sarsa.py")==read(E97/"registration.json")["source"]
    for path in (E96/"compare.py", E96/"open_field.py",RESULTS/"E-0095/learning.py",
                 RESULTS/"E-0095/runtime.py",RESULTS/"E-0094/policy_impl.py"):
        assert digest(path)==ref["sources"][path.name]
    rows=make_fields()
    shapes={(len(r["grid"]),len(r["grid"][0])) for r in rows}
    for source in (E96/"train.jsonl",E96/"stage.jsonl",RESULTS/"E-0095/data/train.jsonl",RESULTS/"E-0095/data/stage.jsonl"):
        for r in lines(source):
            g=r["grid"]
            if all("#" not in row for row in g):
                assert (len(g),len(g[0])) not in shapes
    path=HERE/"diagnostic-fields.json"
    if path.exists():
        assert read(path)==rows
    save(path,rows)
    assert torch.cuda.is_available()
    manifest=dict(code=digest(Path(__file__)),reference=digest(E96/"registration.json"),
                  fields=digest(path),new_arms=ARMS,blocks=BLOCKS,config=CONFIG,budget=trainer.BUDGET,
                  torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    reg=HERE/"registration.json"
    if reg.exists():
        assert read(reg)==json.loads(json.dumps(manifest))
    save(reg,manifest)
    event("C98-QA","Зафиксированы банк диагностики, исходники, CUDA и три контролируемых повтора.",reg)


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
            trainer.train(learner,selected,first if tier==2 else [],tier,i,block,name,label)
            v=trainer.evaluate(learner,[r for r in stage if r["tier"]==tier],name,block/"stage",label)
            stats.append(dict(tier=tier,n=n,finishes=v["successes"],qualified=v["qualified"]))
        result=dict(seed=seed,reward=name,initial=digest(initial),stages=stats,
                    weights=str((block/"weights.pt").relative_to(HERE).as_posix()),commands=learner.commands,
                    updates=learner.updates)
        save(root/"result.json",result)
        print(name,seed,result,flush=True)


if __name__=="__main__":
    prepare()
    # Sanity-check the binary return on a one-command finish and on depletion.
    sample=lines(E96/"train.jsonl")[0]
    ride=StudyRide(sample,"finish-only")
    move=Move((ride.view().dx,ride.view().dy))
    assert ride.step(DIRECTIONS.index(move))==(1.,True) and ride.record()["actual_return"]==1.
    synthetic=dict(sample,name="c98-qa-empty",grid=["ABFR","...."],fuel=1)
    ride=StudyRide(synthetic,"finish-only")
    assert ride.step(0)==(0.,True) and ride.record()["status"]=="EMPTY"
    for name,seed in ARMS:
        run_arm(name,seed)
