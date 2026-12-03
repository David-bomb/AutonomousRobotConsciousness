"""Контрфактическая разметка T00 и полные зарегистрированные поездки O-v2."""
import argparse
from collections import Counter
import copy
from functools import lru_cache
import hashlib
import importlib.util
import json
import multiprocessing
import shutil
import sys
import time
import traceback

from run import (HERE, DATA, G, INAMES, BlindView, MOVES, Environment, Status, append, bank,
                 checked, entries, np, save, sha, torch, weights)
sys.path.insert(0, str(HERE / "outcome"))
from outcome.policy_impl import OutcomeNet, Policy


def selected(name):
    return json.loads((DATA / (name+"-selected.json")).read_text(encoding="utf-8"))


def initialize():
    torch.manual_seed(29004)
    if sha(DATA / "frozen.pt") != selected("O02")["sha256"]:
        raise ValueError("O02 weights changed")
    net = OutcomeNet()
    net.joint.load_state_dict(torch.load(DATA/"frozen.pt", map_location="cpu", weights_only=True))
    return net.eval()


def load(name, device="cpu"):
    net = OutcomeNet().to(device)
    net.load_state_dict(torch.load(DATA/name, map_location=device, weights_only=True))
    return net.eval()


def native_result(env, actions):
    return dict(status=env.status.name, success=int(env.status is Status.SUCCESS),
                steps=env.steps, refuels=env.refuels, repairs=env.repairs, moves=actions)


def duplicate(env):
    branch = copy.copy(env)
    branch._memory = copy.copy(env._memory)
    assert branch._memory is not env._memory and branch._memory.grid == env._memory.grid
    fields = ("view", "level", "steps", "position", "fuel", "health", "refuels", "repairs",
              "status", "last_move", "moved", "health_period", "limit")
    assert all(getattr(branch, key) == getattr(env, key) for key in fields)
    return branch


def collector_init():
    global collector, baseline
    torch.set_num_threads(1)
    archived = G.parent / "guarded/policy_impl.py"
    spec = importlib.util.spec_from_file_location("e0021_guard", archived)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    collector = Policy(initialize())
    baseline = module.load_policy(checked("g05"))


def collect_map(case):
    fam, level = case
    env = Environment(level)
    actions, forks = [], []
    after = 0
    @lru_cache(maxsize=256)
    def base(view):
        return MOVES.index(baseline(view))
    proposal = lru_cache(maxsize=128)(collector.proposal)
    while env.status is Status.RUNNING:
        view = BlindView.observe(env.view)
        if len(forks) < 4 and env.steps >= after:
            original, alt, x = proposal(view)
            a = original[1]
            assert a == base(view)
            if alt is not None:
                branch = duplicate(env)
                step = env.steps
                assert step == len(actions) and alt[1] != a and alt[0] != original[0]
                branch.step(MOVES[alt[1]])
                suffix = [str(alt[1])]
                while branch.status is Status.RUNNING:
                    b = base(BlindView.observe(branch.view))
                    branch.step(MOVES[b])
                    suffix.append(str(b))
                prefix = "".join(actions)
                changed = native_result(branch, prefix + "".join(suffix))
                assert changed["steps"] == len(changed["moves"])
                forks.append(dict(step=step, position=env.position, original=original,
                                  alternative=alt, x=x.tolist(), branch=changed, clone_verified=True))
                after = step + 5
        else:
            a = base(view)
        actions.append(str(a))
        env.step(MOVES[a])
    factual = native_result(env, "".join(actions))
    for pair in forks:
        step = pair["step"]
        path = pair["branch"]["moves"]
        assert path[:step] == factual["moves"][:step] and path[step] != factual["moves"][step]
        pair["delta"] = pair["branch"]["success"] - factual["success"]
    return dict(name=level.title, family=fam, **factual, forks=forks)


def collect():
    rng = np.random.default_rng(29004)
    hold = {r["name"] for r in entries(DATA/"O01d-trips.jsonl") if r["split"]=="diagnostic"}
    train = [v for k,v in bank("train").items() if k not in hold]
    chosen = [train[i] for i in rng.permutation(len(train))[:480]]
    counts = Counter()
    maps = Counter()
    with multiprocessing.get_context("spawn").Pool(3, initializer=collector_init) as pool:
        for i, row in enumerate(pool.imap(collect_map, chosen), 1):
            append("O04d-train.jsonl", row)
            counts.update(p["delta"] for p in row["forks"])
            maps.update(set(p["delta"] for p in row["forks"]))
            if i % 40 == 0:
                print("O04d", i, counts, flush=True)
    all_rows = entries(DATA/"O04d-train.jsonl")
    assert len({r["name"] for r in all_rows}) == len(all_rows) == 480
    save("O04d-counts.json", dict(pairs=dict(counts), maps_by_delta=dict(maps),
         no_dispute=sum(not r["forks"] for r in all_rows), factual_status=dict(Counter(r["status"] for r in all_rows)),
         disputes=sum(counts.values()), changed_outcome_maps=sum(any(q["delta"] for q in r["forks"]) for r in all_rows),
         data_sha=sha(DATA/"O04d-train.jsonl")))


def ride(case, policy, force=False, rng=None):
    fam, lvl = case
    env = Environment(lvl)
    actions, disputed, experience = [], [], []
    threshold = policy.net.threshold.item()
    @lru_cache(maxsize=256)
    def decide(view):
        original, alternative, x = policy.proposal(view)
        with torch.no_grad():
            logit = policy.net.gate(torch.from_numpy(x)).item() if x is not None else 0.
        return original, alternative, x, logit
    while env.status is Status.RUNNING:
        original, alt, x, raw = decide(BlindView.observe(env.view))
        a = original[1]
        if alt is not None:
            if rng is None:
                use = not force and raw > threshold
            else:
                prob = float(1/(1+np.exp(-np.clip((raw-threshold)/.25,-70.,70.))))
                use = rng.random() < prob
                experience.append((x, int(use)))
            if use:
                a = alt[1]
            disputed.append([env.steps, *original, *alt, int(use), raw])
        actions.append(str(a))
        env.step(MOVES[a])
    return dict(name=lvl.title, family=fam, **native_result(env, "".join(actions)),
                disputes=disputed), experience


def evaluate(cases, net, tag, force=False):
    counts, families = Counter(), Counter()
    switches, disputes = 0, 0
    assert not (DATA/(tag+"-dev.jsonl")).exists()
    for case in cases.values():
        row, _ = ride(case, Policy(net), force=force)
        append(tag+"-dev.jsonl", row)
        counts[row["status"]] += 1
        families[row["family"]] += row["success"]
        disputes += len(row["disputes"])
        switches += sum(d[5] for d in row["disputes"])
    result = dict(success=counts["SUCCESS"], statuses=dict(counts), families=dict(families),
                  switches=switches, disputes=disputes)
    save(tag+"-score.json", result)
    if tag in ("O04b","O07p"):
        ref = {r["name"]:(r["status"],r["moves"]) for r in entries(DATA/"O00-dev.jsonl")}
        rows = entries(DATA/(tag+"-dev.jsonl"))
        matched = sum(ref[r["name"]] == (r["status"],r["moves"]) for r in rows)
        save(tag+"-match.json", dict(n=len(rows), matched=matched))
        assert len(rows) == matched == 100
    print(tag, result, flush=True)
    return result


def fit():
    torch.manual_seed(29005)
    rng = np.random.default_rng(29005)
    dataset = DATA/"O04d-train.jsonl"
    count = json.loads((DATA/"O04d-counts.json").read_text())
    assert sha(dataset) == count["data_sha"]
    pairs = [p for r in entries(dataset) for p in r["forks"]]
    x = torch.tensor([p["x"] for p in pairs], device="cuda")
    y = torch.tensor([p["delta"] for p in pairs], device="cuda", dtype=torch.float32)
    net = load("outcome-before.pt","cuda")
    opt = torch.optim.AdamW(net.gate.parameters(), lr=.001, weight_decay=.0001)
    for epoch in range(1,31):
        loss_sum = 0.
        order = rng.permutation(len(pairs))
        for i in range(0,len(order),64):
            idx = torch.tensor(order[i:i+64],device="cuda")
            target = y[idx]
            scores = net.gate(x[idx]).squeeze(-1)
            weights_ = torch.where(target == 0, .15, 1.)
            loss = (weights_*(scores-target).square()).sum()/weights_.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.gate.parameters(),1.)
            opt.step()
            loss_sum += len(idx)*loss.item()
        append("O05s-loss.jsonl", dict(epoch=epoch, weighted_loss=loss_sum/len(order),
               peak_bytes=torch.cuda.max_memory_allocated()))
        weights(net, "O05s-latest.pt")
    dev = bank("dev")
    best = None
    for th, tag in [(0.,"O05s-t0"),(.12,"O05s-t12")]:
        net.threshold.fill_(th)
        weights(net, tag+".pt")
        res = evaluate(dev, load(tag+".pt"), tag)
        key = (res["success"], -res["switches"], th)
        if best is None or key > best:
            best = key
            shutil.copyfile(DATA/(tag+".pt"), DATA/"outcome-sup.pt")
            save("O05s-selected.json",dict(tag=tag, score=res["success"], threshold=th,
                 sha256=sha(DATA/"outcome-sup.pt"), switches=res["switches"]))


def digest(net):
    return hashlib.sha256(b"".join(p.detach().cpu().contiguous().numpy().tobytes()
                                   for p in net.gate.parameters())).hexdigest()


def reinforce():
    torch.manual_seed(29006)
    rng = np.random.default_rng(29006)
    all_cases = bank("train")
    dev = bank("dev")
    factual = entries(DATA/"O04d-train.jsonl")
    picked = [factual[i] for i in rng.permutation(len(factual))[:192]]
    net = load("outcome-sup.pt","cuda")
    opt = torch.optim.Adam(net.gate.parameters(),lr=.0005)
    stash, packages, best = [], 0, -1
    for step in range(1,17):
        weights(net,"O06-current.pt")
        cpu = load("O06-current.pt")
        for prior in picked[(step-1)*12:step*12]:
            row, decisions = ride(all_cases[prior["name"]],Policy(cpu),rng=rng)
            baseline_return = .25+.5*prior["success"]
            adv = row["success"]-baseline_return
            stash.extend((z,a,adv) for z,a in decisions)
            append("O06-train.jsonl",dict(update=step,baseline_return=baseline_return,**row))
        packages += 1
        grad = 0.
        h0 = digest(net)
        if stash:
            x = torch.tensor(np.asarray([s[0] for s in stash]),device="cuda")
            a = torch.tensor([s[1] for s in stash],dtype=torch.float32,device="cuda")
            adv = torch.tensor([s[2] for s in stash],device="cuda")
            logits = (net.gate(x).squeeze(-1)-net.threshold)/.25
            old_prob = logits.detach().sigmoid()
            loss = (adv*torch.nn.functional.binary_cross_entropy_with_logits(
                    logits,a,reduction="none")).sum()/(12*packages)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.gate.parameters(),1.).item()
        if grad:
            before = [p.detach().clone() for p in net.gate.parameters()]
            opt.step()
            with torch.no_grad():
                after_prob = ((net.gate(x).squeeze(-1)-net.threshold)/.25).sigmoid()
                dp = (after_prob-old_prob).abs().max().item()
                shift = sum((p-b).square().sum() for p,b in zip(net.gate.parameters(),before)).sqrt().item()
            append("O06-updates.jsonl",dict(update=step,packages=packages,decisions=len(stash),norm=grad,
                   device=str(x.device),sha_before=h0,sha_after=digest(net),weight_l2=shift,
                   probability_delta=dp,peak_bytes=torch.cuda.max_memory_allocated()))
            assert h0 != digest(net) and dp > 0 and shift > 0 and x.is_cuda
            stash, packages = [], 0
        else:
            append("O06-updates.jsonl",dict(update=step,packages=packages,decisions=len(stash),norm=0.))
            if packages >= 4:
                raise RuntimeError("Четыре пакета без изменения политики")
        tag = f"O06-u{step:02}"
        weights(net,tag+".pt")
        print(tag,grad,flush=True)
        if step in (4,8,16):
            res = evaluate(dev,load(tag+".pt"),tag)
            if res["success"] > best:
                best = res["success"]
                shutil.copyfile(DATA/(tag+".pt"),DATA/"outcome-frozen.pt")
                save("O06-selected.json",dict(tag=tag,score=best,threshold=net.threshold.item(),
                     sha256=sha(DATA/"outcome-frozen.pt"),switches=res["switches"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("O04b","O04d","O05s","O06","O07p"))
    stage = parser.parse_args().stage
    assert (DATA/"O02-complete.json").exists()
    if selected("O02")["score"] > 63:
        t,p = [json.loads((DATA/(s+"-score.json")).read_text())["success"] for s in ("O03t","O03p")]
        assert t-p < 2
    assert (HERE/"evaluation/counterfactual-review.md").is_file()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = [HERE/"run_outcome.py",*(HERE/"outcome").glob("*.py")]
    with (DATA/(stage+"-started.json")).open("x",encoding="utf-8") as f:
        json.dump(dict(start=time.time(), source={p.name:sha(p) for p in source}, joint=selected("O02"),
                       methods=sha(HERE/"evaluation/counterfactual-review.md")),f)
    try:
        if stage in ("O05s","O06"):
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.,.8*1024**3/total))
        if stage == "O04d":
            collect()
        elif stage == "O04b":
            net = initialize()
            weights(net,"outcome-before.pt")
            evaluate(bank("dev"),net,stage)
        elif stage == "O05s":
            fit()
        elif stage == "O06":
            reinforce()
        else:
            evaluate(bank("dev"),load("outcome-frozen.pt"),stage,force=True)
        save(stage+"-complete.json",dict(end=time.time()))
    except BaseException:
        save(stage+"-failed.json",dict(end=time.time(),traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
