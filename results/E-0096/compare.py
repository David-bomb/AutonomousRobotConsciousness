"""Парное сравнение наград на CUDA. Только открытые учебные и этапные поля."""
import json
import sys
import time
from collections import Counter

from open_field import HERE, ROOT, SIZES, excess_penalty
from historical_replay import activate, reference

if __name__ == "__main__":
    activate()

PREVIOUS = ROOT / "results/E-0095"
sys.path.insert(0, str(PREVIOUS))
from common import BUDGET, JOURNAL, SEED, digest, lines, read, save
# common also exposes the E-0094 encoder, which has its own series.py.
sys.path.insert(0, str(PREVIOUS))
from learning import LANES, ROLLOUT, Learner
from runtime import Ride, encode, summarize, tensors
from series import Deck, freeze, restore, snapshot
import torch
from pathlib import Path


def replay_sources():
    modules = ("open_field", "learning", "series", "runtime", "policy_impl")
    files = [HERE/"compare.py", *(Path(sys.modules[m].__file__) for m in modules)]
    return {p.name:digest(p) for p in files}


def event(label, message, artifact):
    row = f"| {label} | {message} [Данные](../../results/E-0096/{artifact.relative_to(HERE).as_posix()}) |"
    text = JOURNAL.read_text(encoding="utf-8")
    if row in text.splitlines():
        return
    before, after = text.split("\n## Поэтапное обучение RL\n", 1)
    tmp = JOURNAL.with_suffix(".c96.tmp")
    tmp.write_text(before.rstrip()+"\n"+row+"\n\n## Поэтапное обучение RL\n"+after, encoding="utf-8")
    tmp.replace(JOURNAL)


class OpenRide(Ride):
    def __init__(self, row, reward_name):
        super().__init__(row)
        self.reward_name = reward_name

    def step(self, action):
        reward, done = super().step(action)
        if reward and self.reward_name == "excess-v1":
            self.cost = excess_penalty(self.env.steps, self.row["shortest"])
            self.total = reward = 1 - self.cost
        return reward, done

    def record(self):
        row = super().record()
        length = self.row["shortest"]
        row.update(reward=self.reward_name, shortest=length,
                   qualified=bool(row["success"] and row["steps"] <= length + (self.row.get("tier") != 1)))
        return row


def wave_train(learner, deck, wanted, reward_name):
    active, completed, records = [], [], []
    used = 0
    while active or used < wanted:
        for _ in range(min(LANES-len(active), max(0, wanted-used))):
            ride = OpenRide(deck.draw(used), reward_name)
            active.append((ride, encode(ride.view()), []))
        actions, logs = learner.actions([state for _,state,_ in active])
        ongoing = []
        for (ride, state, path), action, logp in zip(active, actions, logs):
            reward, done = ride.step(action)
            nxt = encode(ride.view())
            path.append([state,action,reward,nxt,done,0,logp,0.])
            if done:
                completed.append(path)
                records.append(ride.record())
            else:
                ongoing.append((ride,nxt,path))
        used += len(active)
        learner.commands += len(active)
        active = ongoing
    learner.learn(completed)
    return records


@torch.no_grad()
def evaluate(learner, rows, reward_name, folder, label):
    target = folder / "result.json"
    if target.exists():
        return read(target)
    save(folder/"registered.json", dict(maps=[r["name"] for r in rows], greedy=True))
    event(label+"-V", "Зарегистрирована жадная проверка на 16 отложенных картах.", folder/"registered.json")
    learner.net.eval()
    pending = [OpenRide(r,reward_name) for r in rows]
    cache, records = {}, []
    while pending:
        views = [r.view() for r in pending]
        missing = list(dict.fromkeys(v for v in views if v not in cache))
        if missing:
            scores = learner.net(*tensors([encode(v) for v in missing]))
            cache.update(zip(missing, scores.argmax(1).tolist()))
        ongoing = []
        for ride, view in zip(pending, views):
            if ride.step(cache[view])[1]:
                records.append(ride.record())
            else:
                ongoing.append(ride)
        pending = ongoing
    learner.net.train()
    assert {r["name"] for r in records} == {r["name"] for r in rows} and len(records) == 16
    save(folder/"rides.json", records)
    stats = summarize(records)
    stats["per_direction"] = {g:sum(r["qualified"] for r in records if r["group"]%8==g) for g in range(8)}
    save(target, stats)
    event(label+"-V", f"Финиши {stats['successes']}/16, в допуске {stats['qualified']}/16.", target)
    return stats


def deck_seed_for(tier, tier_index):
    return SEED + 2 + 10*tier + tier_index


def train(learner, current, prior, tier, tier_index, folder, reward_name, label, *,
          model_seed=SEED, deck_seed=None):
    if deck_seed is None:
        deck_seed = deck_seed_for(tier, tier_index)
    info = folder/"registered.json"
    if info.exists():
        saved = read(info)
        if ("model_seed" in saved or "deck_seed" in saved) and (
                saved.get("model_seed") != model_seed or saved.get("deck_seed") != deck_seed):
            raise ValueError(f"Model or deck seed differs from {info}")
    checkpoint = folder/"state.pt.gz"
    track = folder/"train.jsonl"
    target = folder/"train-result.json"
    if target.exists():
        restore(checkpoint, learner)
        return
    ids = {r["name"] for r in current}
    assert all(r["name"].startswith("c96-train-") for r in current + prior)
    if not info.exists():
        save(info, dict(current=sorted(ids), review=[r["name"] for r in prior], budget=BUDGET,
                        reward=reward_name, start_updates=learner.updates,
                        model_seed=model_seed, deck_seed=deck_seed))
    event(label, "Зарегистрировано обучение SARSA на CUDA.", info)
    deck = Deck(current, prior, deck_seed, False)
    covered, used, offset = set(), 0, 0
    if checkpoint.exists():
        state = restore(checkpoint, learner)
        deck, covered, used, offset = state["deck"], state["covered"], state["local"], state["records_size"]
    if track.exists() and track.stat().st_size != offset:
        assert track.stat().st_size > offset
        with track.open("rb+") as f:
            f.seek(offset)
            (folder/f"uncredited-{time.time_ns()}.jsonl").write_bytes(f.read())
            f.truncate(offset)
    last_saved = used
    while used < BUDGET or not ids <= covered:
        records = wave_train(learner, deck, min(ROLLOUT,BUDGET-used) if used<BUDGET else ROLLOUT, reward_name)
        used += sum(row["steps"] for row in records)
        covered.update(r["name"] for r in records)
        with track.open("a",encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record,separators=(",",":"))+"\n")
        if used-last_saved >= 8192 or (used >= BUDGET and ids<=covered):
            snapshot(checkpoint,learner,deck,covered,used,track.stat().st_size)
            last_saved = used
    rows = lines(track)
    stats = summarize(rows)
    assert stats["commands"] == used and ids <= covered
    stats["updates"] = learner.updates-read(info)["start_updates"]
    freeze(learner.net, folder/"weights.pt")
    stats["weights_sha256"] = digest(folder/"weights.pt")
    save(target,stats)
    event(label, f"Обучение завершено, финиши {stats['successes']}/{stats['episodes']}, команд {used}.", target)


def run_arm(reward_name, bank, original):
    folder = HERE / reward_name
    config = dict(method="sarsa", lr=.0003, batch=48, epsilon=[.5,.1])
    learner = Learner(config)
    assert next(learner.net.parameters()).is_cuda
    folder.mkdir(exist_ok=True)
    if not (folder/"initial.pt").exists():
        freeze(learner.net, folder/"initial.pt")
    prior, stages = [], []
    for tier in range(1,4):
        pool = [r for r in bank["train"] if r["tier"] == tier]
        val = [r for r in bank["stage"] if r["tier"] == tier]
        for index, n in enumerate(SIZES):
            label = f"C96-{reward_name}-P{tier}-N{n}"
            block = folder / f"p{tier}-n{n}"
            train(learner,pool[:n],prior,tier,index,block,reward_name,label)
            stats = evaluate(learner,val,reward_name,block/"stage",label)
            stages.append(dict(tier=tier,n=n,finishes=stats["successes"],qualified=stats["qualified"]))
            if stats["qualified"] == 16:
                prior.extend(pool[:n])
                break
        else:
            break
    transfer = evaluate(learner,original,reward_name,folder/"transfer",f"C96-{reward_name}-TRANSFER")
    result = dict(stages=stages, transfer=dict(finishes=transfer["successes"], qualified=transfer["qualified"]),
                  final_weights=(block/"weights.pt").relative_to(HERE).as_posix(), commands=learner.commands,
                  updates=learner.updates,initial_sha256=digest(folder/"initial.pt"))
    save(folder/"result.json",result)
    print(reward_name,result,flush=True)
    return result


def main():
    assert torch.cuda.is_available()
    bank = {name:lines(HERE/f"{name}.jsonl") for name in ("train","stage")}
    original = [r for r in lines(PREVIOUS/"data/stage.jsonl") if r["stage"] == 1]
    assert len(original) == 16
    qa = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
              train=digest(HERE/"train.jsonl"),stage=digest(HERE/"stage.jsonl"),seed=SEED,
              transfer_bank=digest(PREVIOUS/"data/stage.jsonl"),
              sources=replay_sources())
    for rows in bank.values():
        for tier in range(1,4):
            part = [r for r in rows if r["tier"] == tier]
            for n in (16,32,80) if rows is bank["train"] else (16,):
                assert Counter(r["group"] for r in part[:n]) == {i:n//8 for i in range(8)}
    assert {r["geometry"] for r in bank["train"]}.isdisjoint(r["geometry"] for r in bank["stage"])
    for length in range(1,9):
        vals = [excess_penalty(t,length) for t in range(length,150)]
        assert vals == sorted(vals) and vals[0] == 0 and vals[-1] == .15
    if qa != reference(HERE):
        raise ValueError("E-0096 replay differs from its registration")
    if sys.argv[1:] == ["--check-registration"]:
        print("E-0096 replay registration OK")
        return
    event("C96-QA","Банк 240 + 48, расстояния и баланс направлений проверены. Зарегистрирован парный запуск.", HERE/"registration.json")
    results = {name:run_arm(name,bank,original) for name in ("finish-v1","excess-v1")}
    assert len({r["initial_sha256"] for r in results.values()})==1
    save(HERE/"result.json",results)


if __name__ == "__main__":
    main()
