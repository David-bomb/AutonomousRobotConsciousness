"""E-0099. Контроль, повтор и расширение при фиксированном бюджете SARSA."""
import random
import sys
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"E-0098"))
import probe
from coverage_training import evalsets
from study import CONFIG, E96, JOURNAL, digest, learning, lines, read, replay_plan, save, torch, trainer
from open_field import create_map, excess_penalty
from sampling import RetryDeck

NAME="log-linear-exp"
BASE=E96/"excess-v1/p2-n80"
ARMS={"uniform-80":80,"retry-80":80,"uniform-100":100,"uniform-200":200,"uniform-500":500}


class RewardRide(trainer.OpenRide):
    def __init__(self,row,reward_name):
        if reward_name!=NAME:
            raise ValueError(reward_name)
        super().__init__(row,"excess-v1")

    def record(self):
        return dict(super().record(),reward=NAME)


def event(label,message,artifact):
    row=f"| {label} | {message} [Данные](../../results/E-0099/{artifact.relative_to(HERE).as_posix()}) |"
    text=JOURNAL.read_text(encoding="utf-8")
    if row not in text.splitlines():
        header="\n## Почему SARSA теряет финиш (E-0098)\n"
        before,after=text.split(header,1)
        tmp=JOURNAL.with_suffix(".c99.tmp")
        tmp.write_text(before.rstrip()+"\n"+row+"\n"+header+after,encoding="utf-8")
        tmp.replace(JOURNAL)


def shape(r):
    return tuple(sorted((len(r["grid"]),len(r["grid"][0]))))


def extend(existing,total,shapes,seed,split,occupied):
    result=list(existing)
    rng=random.Random(seed)
    for i in range(len(existing),total):
        while True:
            w,h=rng.choice(shapes)
            if rng.randrange(2):
                w,h=h,w
            row=create_map(2,i,split,rng,w,h)
            grid=tuple(row["grid"])
            if grid not in occupied:
                break
        occupied.add(grid)
        result.append(row)
    return result


def checked_save(path,value):
    if path.exists() and read(path)!=value:
        raise ValueError(f"Изменилась регистрация {path.name}")
    save(path,value)


def prepare():
    expected=replay_plan(HERE)
    if digest(BASE/"weights.pt")!=read(BASE/"train-result.json")["weights_sha256"]:
        raise ValueError("E-0099 initial weights changed")
    bank=lines(E96/"train.jsonl")
    old=[r for r in bank if r["tier"]==2]
    prior=[r for r in bank if r["tier"]==1][:16]
    sets=evalsets()
    occupied={tuple(r["grid"]) for rows in [bank,*sets.values()] for r in rows}
    train_shapes=sorted({shape(r) for r in old})
    val_shapes=sorted({shape(r) for r in sets["p2"]})
    assert set(train_shapes).isdisjoint(shape(r) for rows in sets.values() for r in rows)
    train=extend(old,500,train_shapes,99001,"train-extension",occupied)
    fresh=extend([],100,val_shapes,99002,"fresh-val",occupied)
    assert train[:80]==old and len(set(r["name"] for r in train))==500
    for key,rows in (("train",train),("fresh-val",fresh)):
        if read(HERE/f"{key}.json")!=rows:
            raise ValueError(f"E-0099 changed bank: {key}")
    sets["fresh100"]=fresh
    sets["train80"]=old
    for length in range(1,10):
        costs=[excess_penalty(length+extra,length) for extra in range(55)]
        assert costs==sorted(costs) and costs[0]==0<costs[1] and costs[-1]==.15
    assert torch.cuda.is_available()
    plan=dict(reward=NAME,implementation="E-0096/open_field.excess_penalty",seed=95002,
              sources={p.name:digest(p) for p in (Path(__file__),HERE/"sampling.py",E96/"compare.py",E96/"open_field.py")},
              weights=digest(BASE/"weights.pt"),checkpoint=digest(BASE/"state.pt.gz"),
              arms=ARMS,budget=trainer.BUDGET,config=CONFIG,gpu=torch.cuda.get_device_name(),
              train=digest(HERE/"train.json"),validation=digest(HERE/"fresh-val.json"),
              sets={k:[r["name"] for r in rows] for k,rows in sets.items()})
    if plan!=expected:
        raise ValueError("E-0099 replay differs from its registration")
    return train,prior,sets


def evaluate(net,sets,dest):
    net.eval()
    groups={}
    with patch.object(probe,"StudyRide",RewardRide):
        for name,rows in sets.items():
            samples=probe.trips(net,rows,NAME,"greedy")
            save(dest/f"{name}.json",samples)
            groups[name]=dict(probe.counts(samples),mean_return=sum(r["actual_return"] for r in samples)/len(samples))
    save(dest/"summary.json",groups)
    return groups


def run():
    train,prior,sets=prepare()
    root=HERE/"baseline"
    archived=probe.network(BASE/"weights.pt")
    scores={"baseline":evaluate(archived,sets,root)}
    original=read(BASE/"stage/rides.json")
    assert {r["name"]:r["commands"] for r in original}=={r["name"]:r["commands"] for r in read(root/"p2.json")}
    seed_rides=read(root/"train80.json")
    event("C99-BASE","Проверены CUDA, исходные ленты P2 и замороженный снимок на всех наборах.",root/"summary.json")
    vanilla_wave=trainer.wave_train
    def retry_wave(learner,deck,wanted,reward_name):
        if deck.i==0:
            deck.observe(seed_rides,"baseline-train")
        rides=vanilla_wave(learner,deck,wanted,reward_name)
        deck.observe(rides,f"train-through-{deck.i}")
        return rides
    for name,n in ARMS.items():
        learner=learning.Learner(CONFIG.copy())
        assert next(learner.net.parameters()).is_cuda
        trainer.restore(BASE/"state.pt.gz",learner)
        before=learner.updates
        learner.net.train()
        folder=HERE/name
        retry=name=="retry-80"
        torch.cuda.reset_peak_memory_stats()
        with patch.multiple(trainer,OpenRide=RewardRide,event=event,
                            Deck=RetryDeck if retry else trainer.Deck,
                            wave_train=retry_wave if retry else vanilla_wave):
            trainer.train(learner,train[:n],prior,2,3,folder,NAME,"C99-"+name)
        saved=trainer.restore(folder/"state.pt.gz",learner)
        assert learner.updates>before and digest(folder/"weights.pt")!=digest(BASE/"weights.pt")
        if retry:
            save(folder/"retry-assignments.json",saved["deck"].retries)
        save(folder/"device.json",dict(gpu=torch.cuda.get_device_name(),updates=learner.updates-before,
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),draws=saved["deck"].i))
        scores[name]=evaluate(learner.net,sets,folder/"frozen")
        event("C99-"+name+"-V","Замороженные веса, жадный выбор, пять прежних наборов и новая сотня. Учебные 80 оценены отдельно.",folder/"frozen/summary.json")
        print(name,[(k,v["finishes"]) for k,v in scores[name].items()],flush=True)
    save(HERE/"result.json",scores)


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        prepare()
        print("E-0099 replay inputs verified")
    elif sys.argv[1:]:
        sys.exit("Expected no arguments or --check")
    else:
        run()
