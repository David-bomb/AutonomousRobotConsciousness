import argparse
from collections import Counter

from common import (BANK, DEV, REF, RUN, BlindView, Encoder, MOVES, Status, admitted, append, env, initial,
                    json, np, output, read, sha, split, tensors, torch, write)


def episode(model, row, rng=None, original=False):
    scene = env(row)
    encoder = Encoder(model.source)
    device = next(model.delta.parameters()).device
    data, moves = [], []
    with torch.no_grad():
        while scene.status is Status.RUNNING:
            encoded = encoder.encode(BlindView.observe(scene.view))
            if original:
                action = encoded[3]
            else:
                p = model(*tensors(encoded, device))
                if rng is None:
                    action = int(p.argmax())
                else:
                    prob = p.cpu().numpy().astype(float)
                    action = int(rng.choice(8, p=prob/prob.sum()))
                    if np.count_nonzero(prob) > 1:
                        data.append((encoded[:4], action))
            moves.append(str(action))
            scene.step(MOVES[action])
    return dict(name=row["name"], family=row["family"], status=scene.status.name, success=int(scene.status is Status.SUCCESS),
                steps=scene.steps, moves="".join(moves), refuels=scene.refuels, repairs=scene.repairs,
                reward=float(scene.status is Status.SUCCESS)-.0005*min(scene.steps,200)), data


def evaluate(model, out, tag, original=False):
    reference = {r["name"]: r for r in read(admitted(REF))}
    result = []
    for row in read(admitted(DEV)):
        e, _ = episode(model, row, original=original)
        if original and any(e[k] != reference[e["name"]][k] for k in ("success", "moves", "status", "steps")):
            raise ValueError(f"baseline mismatch on {e['name']}")
        append(out / (tag+".jsonl"), e)
        result.append(e)
    wins = [e for e in result if e["success"]]
    record = dict(tag=tag, score=len(wins), win_steps=sum(e["steps"] for e in wins),
                  steps=sum(e["steps"] for e in result), stops=Counter(e["status"] for e in result),
                  by_family=Counter(e["family"] for e in wins),
                  gains=[e["name"] for e in wins if not reference[e["name"]]["success"]],
                  losses=[e["name"] for e in result if not e["success"] and reference[e["name"]]["success"]])
    append(out / "scores.jsonl", record)
    return record


def warm(mode):
    model = initial()
    model.temperature.fill_(json.loads((RUN/"AM01t/result.json").read_text())["temperature"])
    model.max_mode.fill_(mode == "MAX")
    return model


def baseline_dev(out):
    model = warm("SUM")
    results = []
    for b in (0., .22, .40):
        model.base_mass.fill_(b)
        r = evaluate(model, out, f"SUM-b{round(100*b):02}")
        results.append((r["score"], -r["win_steps"], b))
    b = max(results)[2]
    for mode in ("SUM", "MAX"):
        model = warm(mode)
        model.base_mass.fill_(b)
        torch.save(model.state_dict(), out/(mode+".pt"))
        if mode == "MAX":
            evaluate(model, out, "MAX-selected")
    write(out/"result.json", dict(base_mass=b, candidates=results,
          weights={mode: sha(out/(mode+".pt")) for mode in ("SUM","MAX")}))


def stack(data):
    # A currently occupied station is removed from the candidate list. Its absence is
    # represented by zero mass, including in the MAX control.
    n = len(data)
    width = max(len(row[0][1]) for row in data)
    x = np.zeros((n, width, 36), np.float32)
    rank = np.full((n, width), -np.inf, np.float32)
    commands = np.zeros((n, width), np.int64)
    base = np.empty(n, np.int64)
    action = np.empty(n, np.int64)
    for i, ((features, scores, proposal, reference_move), chosen_move) in enumerate(data):
        k = len(scores)
        x[i,:k], rank[i,:k], commands[i,:k] = features, scores, proposal
        base[i], action[i] = reference_move, chosen_move
    return tuple(torch.as_tensor(a, device="cuda") for a in (x, rank, commands, base, action))


def frozen_warm(mode):
    m = initial()
    path = RUN/"AM02"/(mode+".pt")
    if sha(path) != json.loads((path.parent/"result.json").read_text())["weights"][mode]:
        raise ValueError("warm model changed")
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return m


def train(out, mode, pilot):
    fixed, model = frozen_warm(mode), frozen_warm(mode)
    model.delta.cuda()
    opt = torch.optim.Adam(model.delta.parameters(), lr=.0007)
    maps = np.random.default_rng(78003)
    noise = np.random.default_rng(78004)
    start = 1
    if not pilot:
        state = torch.load(RUN/("AM03p-"+mode)/"resume.pt", weights_only=True, map_location="cpu")
        model.delta.load_state_dict(state["delta"])
        opt.load_state_dict(state["opt"])
        maps.bit_generator.state, noise.bit_generator.state = state["maps"], state["noise"]
        start = state["update"]+1
    bank = read(admitted(BANK))
    ids = sum(split()["fit"], [])
    for update in range(start, 5 if pilot else 33):
        old = [p.detach().clone() for p in model.delta.parameters()]
        checks = []
        opt.zero_grad()
        for i in maps.choice(ids, 12, replace=False):
            control, _ = episode(fixed, bank[i])
            row, data = episode(model, bank[i], noise)
            adv = row["reward"]-control["reward"]
            append(out/"episodes.jsonl", dict(update=update, train=row, control=control, advantage=adv))
            if not data:
                continue
            x, rank, commands, base, act = stack(data)
            probs = model(x, rank, commands, base)
            selected = probs.gather(1,act[:,None])
            if not (selected > 0).all():
                raise ValueError("sampled physical action outside support")
            (-adv/12/len(data)**.5 * selected.log().sum()).backward()
            checks.append((x[:16],rank[:16],commands[:16],base[:16],probs[:16].detach()))
        grad = float(torch.nn.utils.clip_grad_norm_(model.delta.parameters(),1.))
        opt.step()
        with torch.no_grad():
            shift = max(float((a-b).abs().max()) for a,b in zip(model.delta.parameters(),old))
            dp = max((float((model(x,r,c,b)-p).abs().max()) for x,r,c,b,p in checks), default=0.)
        peak = torch.cuda.max_memory_reserved()
        append(out/"updates.jsonl", dict(update=update,grad=grad,weights=shift,physical=dp,device="cuda",
               gpu=torch.cuda.get_device_name(),peak=peak))
        if not np.isfinite(grad) or not np.isfinite(dp) or peak > .45*1024**3:
            raise ValueError("GPU pilot or budget")
        if update in (8,16,32):
            torch.save(model.state_dict(), out/f"rl-{update:02}.pt")
        if pilot and min(grad, shift, dp) > 0:
            break
        if pilot and update == 4:
            write(out/"closed.json",dict(reason="no physical reward update")); return
    torch.save(dict(update=update,delta=model.delta.state_dict(),opt=opt.state_dict(),
                    maps=maps.bit_generator.state,noise=noise.bit_generator.state),out/"resume.pt")


def after(out, mode):
    best = None
    for u in (8,16,32):
        path = RUN/("AM03t-"+mode)/f"rl-{u:02}.pt"
        m = initial()
        m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        r = evaluate(m,out,f"rl-{u:02}")
        order = (r["score"],-r["win_steps"],-u)
        if best is None or order>best:
            best=order
            (out/"frozen.pt").write_bytes(path.read_bytes())
            write(out/"selection.json", dict(update=u,score=r["score"],sha=sha(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=("AM00","AM02","AM03p","AM03t","AM04"))
    p.add_argument("--mode",choices=("SUM","MAX"))
    a = p.parse_args()
    if (a.tag in ("AM03p","AM03t","AM04")) != bool(a.mode):
        p.error("specify one registered mode for each RL arm")
    torch.set_num_threads(1)
    out = output(a.tag+("-"+a.mode if a.mode else ""))
    if a.tag == "AM00": evaluate(initial(),out,"original",True)
    elif a.tag == "AM02": baseline_dev(out)
    elif a.tag == "AM04": after(out,a.mode)
    else: train(out,a.mode,a.tag=="AM03p")
