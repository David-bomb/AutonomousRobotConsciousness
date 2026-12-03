"""Physical T01 REINFORCE and E18-dev evaluation for the registered E86 arms."""

import argparse
from collections import Counter
import json
from time import perf_counter

from base86 import BlindView, DEV, MOVES, RUNS, Status, append, collection, env, output, read_bank, save, sha
from actor86 import Actor, Head
import numpy as np
import torch


ARMS = ("both", "none")


def initial(device):
    torch.manual_seed(86003)
    return Head().to(device)


def budget():
    return json.loads((RUNS/"CW01/result.json").read_bytes())["budget"]


def rollout(model, mode, row, rng=None, comparison=None):
    state = env(row)
    actor = Actor(mode, budget())
    device = next(model.parameters()).device
    moves, memory = [], []
    shared_actions = changed = 0
    first_change = None
    with torch.no_grad():
        while state.status is Status.RUNNING:
            f, prior = actor.inputs(BlindView.observe(state.view))
            x = torch.from_numpy(f).to(device)
            p = torch.from_numpy(prior).to(device)
            logits = model(x, p)
            greedy = int(logits.argmax())
            if comparison is not None:
                other = int(comparison(x, p).argmax())
                shared_actions += 1
                if other != greedy:
                    changed += 1
                    if first_change is None:
                        first_change = [len(moves), greedy, other]
            a = greedy
            if rng is not None and np.count_nonzero(prior > -9999) > 1:
                probs = logits.softmax(-1).cpu().numpy().astype(np.float64)
                a = int(rng.choice(8, p=probs/probs.sum()))
                memory.append((f, prior, a, float(logits.log_softmax(-1)[a])))
            moves.append(str(a))
            state.step(MOVES[a])
    actor.clear()
    record = {"name":row["name"], "family":row["family"], "status":state.status.name,
              "success":int(state.status is Status.SUCCESS), "moves":"".join(moves),
              "steps":state.steps, "refuels":state.refuels, "repairs":state.repairs,
              "same_inputs":shared_actions,"different_argmax":changed,"first_local_change":first_change}
    return record, memory


def training_arm(out, mode, tag, target_updates, train, fit):
    model = initial("cuda")
    reference = initial("cuda").eval()
    offset = 0
    n_prev = win_prev = 0
    rng = np.random.default_rng(86004)
    optimizer = torch.optim.Adam(model.parameters(), lr=.015)
    if tag == "CW03":
        prev = torch.load(RUNS/"CW03p"/f"resume-{mode}.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(prev["head"])
        optimizer.load_state_dict(prev["optimizer"])
        rng.bit_generator.state = prev["rng"]
        n_prev, win_prev, offset = prev["n"], prev["wins"], prev["update"]
    durations = []
    torch.cuda.reset_peak_memory_stats()
    for u in range(offset+1, target_updates+1):
        tic = perf_counter()
        block = []
        rewards = []
        baseline = win_prev/n_prev if n_prev else .5
        optimizer.zero_grad(set_to_none=True)
        for i in fit[(u-1)*4:u*4]:
            record, decisions = rollout(model, mode, train[i], rng)
            reward = record["success"]
            rewards.append(reward)
            append(out/f"episodes-{mode}.jsonl", dict(update=u, baseline=baseline, episode=record,
                   decision_count=len(decisions), sampled=[{"command":a,"log_p":lp} for _,_,a,lp in decisions]))
            if not decisions:
                continue
            fs, ps, choices, behavior_logs = zip(*decisions)
            x = torch.as_tensor(np.stack(fs), device="cuda")
            p = torch.as_tensor(np.stack(ps), device="cuda")
            act = torch.tensor(choices, device="cuda")
            logits = model(x, p)
            lp = logits.log_softmax(-1).gather(1, act[:,None]).squeeze(1)
            err = float((lp.detach()-torch.tensor(behavior_logs,device="cuda")).abs().max())
            if err > 2e-5:
                raise ValueError(f"recomputed behavior logprob differs {err}")
            loss = -(reward-baseline)*lp.sum()/4
            loss.backward()
            block.append((x,p,logits.detach()))
        original = [v.detach().clone() for v in model.parameters()]
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1))
        if not np.isfinite(norm):
            raise ValueError("nonfinite physical gradient")
        optimizer.step()
        with torch.no_grad():
            shift = max(float((v-old).abs().max()) for v,old in zip(model.parameters(),original))
            n_steps = changed_step = changed_start = 0
            dp = 0.
            examples = []
            for x,p,before in block:
                after = model(x,p)
                frozen = reference(x,p)
                a0,a1,ai = before.argmax(1), after.argmax(1), frozen.argmax(1)
                step_changes = a0 != a1
                changed_step += int(step_changes.sum())
                changed_start += int((a1 != ai).sum())
                n_steps += len(x)
                dp = max(dp,float((after.softmax(1)-before.softmax(1)).abs().max()))
                for j in step_changes.nonzero().flatten()[:2].tolist():
                    examples.append({"features":x[j].tolist(),"prior":p[j].tolist(),
                                     "before":before[j].tolist(),"after":after[j].tolist(),
                                     "start":int(ai[j]),"old":int(a0[j]),"new":int(a1[j])})
            if not np.isfinite(shift+dp):
                raise ValueError("nonfinite update")
            elapsed = perf_counter()-tic
            durations.append(elapsed)
            append(out/f"updates-{mode}.jsonl", {
                "update":u,"seconds":elapsed,"rewards":rewards,"baseline":baseline,"gradient_norm":norm,
                "max_weight_change":shift,"max_probability_change":dp,"n_shared":n_steps,
                "changed_argmax_this_step":changed_step,"changed_argmax_since_start":changed_start,
                "example_changes":examples,"device":torch.cuda.get_device_name(),
                "memory_reserved":torch.cuda.max_memory_reserved()})
        win_prev += sum(rewards)
        n_prev += len(rewards)
    torch.save({"mode":mode,"budget":budget(),"head":{k:v.cpu() for k,v in model.state_dict().items()}},
               out/f"{mode}.pt")
    if tag == "CW03p":
        torch.save({"head":model.state_dict(),"optimizer":optimizer.state_dict(),"rng":rng.bit_generator.state,
                    "n":n_prev,"wins":win_prev,"update":target_updates},out/f"resume-{mode}.pt")
    return {"seconds_per_update":durations,"wins":win_prev,"episodes":n_prev}


def train_stage(out, tag):
    train,index,split = collection()
    if not torch.cuda.is_available():
        raise RuntimeError("registered CUDA device unavailable")
    n = 2 if tag == "CW03p" else json.loads((RUNS/"CW03p/result.json").read_bytes())["selected_updates"]
    result = {mode:training_arm(out,mode,tag,n,train,split["fit"]) for mode in ARMS}
    if tag == "CW03p":
        slower = max(np.mean(v["seconds_per_update"]) for v in result.values())
        result["selected_updates"] = 24 if slower <= 35 else 12 if slower <= 90 else 6
        result["slower_arm_seconds_per_update"] = slower
    result.update(torch_version=str(torch.__version__),cuda=str(torch.version.cuda),updates_executed=n)
    save(out/"result.json",result)


def evaluate(out):
    dev = read_bank(DEV)
    if len(dev) != 100 or len({r["name"] for r in dev}) != 100:
        raise ValueError("expected full E18-dev")
    scores = {}
    for mode in ARMS:
        start = initial("cpu").eval()
        trained = initial("cpu").eval()
        weights = RUNS/"CW03"/f"{mode}.pt"
        data = torch.load(weights,map_location="cpu",weights_only=True)
        if data["mode"] != mode or data["budget"] != budget():
            raise ValueError("incorrect trained state")
        trained.load_state_dict(data["head"])
        comparison = {}
        for tag, model, compare in [("start",start,trained),("rl",trained,start)]:
            label = mode+"-"+tag
            before = perf_counter()
            results = []
            for row in dev:
                r,_ = rollout(model,mode,row,comparison=compare)
                results.append(r)
                append(out/f"{label}.jsonl",r)
            scores[label] = {"success":sum(r["success"] for r in results),"steps":sum(r["steps"] for r in results),
                             "families":{f:sum(r["success"] for r in results if r["family"]==f)
                                         for f in sorted({r["family"] for r in results})},
                             "terminals":dict(Counter(r["status"] for r in results)),
                             "shared_input_changes":sum(r["different_argmax"] for r in results),
                             "elapsed":perf_counter()-before}
            comparison[tag] = results
            save(out/"progress.json",scores)
        pairs = list(zip(comparison["start"],comparison["rl"]))
        scores[mode+"-delta"] = {
            "wins":[a["name"] for a,b in pairs if b["success"]>a["success"]],
            "losses":[a["name"] for a,b in pairs if b["success"]<a["success"]],
            "changed_tapes":sum(a["moves"]!=b["moves"] for a,b in pairs)}
    target = out/"frozen.pt"
    target.write_bytes((RUNS/"CW03/both.pt").read_bytes())
    scores["frozen_sha256"] = sha(target)
    save(out/"result.json",scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag",choices=("CW03p","CW03","CW04"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=output(args.tag)
    try:
        if args.tag == "CW04":
            evaluate(out)
        else:
            train_stage(out,args.tag)
    except Exception as exc:
        save(out/"failure.json",{"error":repr(exc)})
        raise
