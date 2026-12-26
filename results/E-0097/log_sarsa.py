"""Опыт E-0097 с изолированной копией настроек процесса тренера E-0096."""
import math
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "E-0096"
sys.path.insert(0,str(BASE))
from historical_replay import activate, reference
if __name__ == "__main__":
    activate()
import compare as trainer
from common import JOURNAL, digest, lines, read, save
from learning import Learner
from open_field import excess_penalty
from series import freeze
import torch


def log_penalty(commands, shortest):
    excess = max(0, commands-shortest)
    scale = max(2, shortest/2)
    if excess >= 6*scale:
        return .15
    return .15 * math.log1p(excess/scale) / math.log(7)


class LogRide(trainer.OpenRide):
    def step(self, action):
        reward, done = super().step(action)
        if self.reward_name == "log-v1" and reward:
            self.cost = log_penalty(self.env.steps, self.row["shortest"])
            self.total = reward = 1-self.cost
        return reward, done


def event(label, message, artifact):
    label = label.replace("C96-", "C97-")
    row = f"| {label} | {message} [Данные](../../results/E-0097/{artifact.relative_to(HERE).as_posix()}) |"
    text = JOURNAL.read_text(encoding="utf-8")
    if row in text.splitlines():
        return
    before, after = text.split("\n## SARSA на открытом поле (E-0096)\n", 1)
    tmp = JOURNAL.with_suffix(".c97.tmp")
    tmp.write_text(before.rstrip()+"\n"+row+"\n\n## SARSA на открытом поле (E-0096)\n"+after,encoding="utf-8")
    tmp.replace(JOURNAL)


def evaluate_snapshot(weights, rows, reward_name, destination, label):
    registration = destination/"weights.json"
    identity = dict(weights_sha256=digest(weights),maps=[r["name"] for r in rows],reward=reward_name)
    if registration.exists():
        assert read(registration) == identity
    save(registration,identity)
    learner = Learner(dict(method="sarsa",lr=.0003,batch=48,epsilon=[.5,.1]))
    learner.net.load_state_dict(torch.load(weights,weights_only=True,map_location="cuda")["state"])
    trainer.evaluate(learner,rows,reward_name,destination,label)


def main():
    assert torch.cuda.is_available()
    ref = reference(BASE)
    prior = HERE.parent/"E-0095"
    if trainer.replay_sources() != ref["sources"]:
        raise ValueError("E-0097 loaded unregistered training sources")
    for name in ("train","stage"):
        assert digest(BASE/f"{name}.jsonl")==ref[name]
    original_path = prior/"data/stage.jsonl"
    assert digest(original_path)==ref["transfer_bank"]
    bank = {name:lines(BASE/f"{name}.jsonl") for name in ("train","stage")}
    original = [row for row in lines(original_path) if row["stage"]==1]
    assert len(original)==16
    config = dict(method="sarsa",lr=.0003,batch=48,epsilon=[.5,.1])
    init = HERE/"log-v1/initial.pt"
    initial_hash = read(BASE/"excess-v1/result.json")["initial_sha256"]
    for length in range(1,9):
        values = [log_penalty(t,length) for t in range(length,length+80)]
        assert values[0]==0 and 0<values[1]<.15 and values==sorted(values) and values[-1]==.15
        assert values[1]>excess_penalty(length+1,length)
    registration = dict(source=digest(Path(__file__)),baseline_registration=digest(BASE/"registration.json"),
                        data={key:ref[key] for key in ("train","stage","transfer_bank")},
                        common_initial=initial_hash,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                        torch=torch.__version__,config=config,seed=trainer.SEED,budget=trainer.BUDGET)
    if registration != reference(HERE) or (init.exists() and digest(init) != initial_hash):
        raise ValueError("E-0097 replay differs from its registration")
    if sys.argv[1:] == ["--check-registration"]:
        print("E-0097 replay registration OK")
        return
    model = Learner(config)
    if not init.exists():
        init.parent.mkdir(exist_ok=True)
        freeze(model.net,init)
    assert digest(init)==initial_hash
    event("C97-QA","Проверены CUDA, исходные веса, файлы карт, код тренера и границы log-v1.", HERE/"registration.json")
    # Bind the archived training loop to this experiment only in this process.
    # The preceding archive hashes pin the loop and the exact simulation interface.
    with patch.multiple(trainer,HERE=HERE,OpenRide=LogRide,event=event):
        result = trainer.run_arm("log-v1",bank,original)
        weights = HERE/result["final_weights"]
        last = result["stages"][-1]
        fields = {}
        for tier in range(1,4):
            rows = [r for r in bank["stage"] if r["tier"]==tier]
            if tier == last["tier"]:
                folder = weights.parent/"stage"
                assert {r["name"] for r in rows}==set(read(folder/"registered.json")["maps"])
                event(f"C97-FINAL-P{tier}","Использованы сохранённые поездки тех же весов и карт.",folder/"result.json")
            else:
                folder = HERE/"final-fields"/f"p{tier}"
                evaluate_snapshot(weights,rows,"log-v1",folder,f"C97-FINAL-P{tier}")
            fields[str(tier)] = str((folder/"rides.json").relative_to(HERE).as_posix())
        second = [r for r in bank["stage"] if r["tier"]==2]
        for arm, directory in (("excess-v1",BASE),("log-v1",HERE)):
            early = directory/arm/"p1-n16/weights.pt"
            evaluate_snapshot(early,second,arm,HERE/"matched-budget"/arm,f"C97-MATCH-{arm}")
    save(HERE/"result.json",dict(training=result,fields=fields,transfer="log-v1/transfer/rides.json"))


if __name__=="__main__":
    main()
