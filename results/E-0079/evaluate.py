"""E79 registered deterministic panels, single-journey selector and paired diagnostics."""
import argparse
from collections import Counter
from datetime import datetime, timezone

from common import (DEV, RUN, TRAIN, BlindView, Environment, Level, MOVES, Status, append, drive, dump,
                    model, np, panels, read, rows, sha, start, torch)
from policy_impl import PublicEncoder, load_policy, routing_features

ARMS = ("joint", "own")


def native_one(out, ident, r, weights):
    append(out/"calls.jsonl", dict(id=ident, name=r["name"], utc=datetime.now(timezone.utc).isoformat()))
    actor = load_policy(weights)
    scene = Environment(Level.parse("\n".join([r["name"], f'{r["fuel"]} {r["health"]}', *r["grid"]])))
    moves = []
    features = routing_features(BlindView.observe(scene.view))
    with torch.inference_mode():
        chosen = int(actor.model.router(torch.from_numpy(features)).item() > 0)
        while scene.status is Status.RUNNING:
            view = BlindView.observe(scene.view)
            if not np.array_equal(features, routing_features(view)):
                raise ValueError("the stationary routing key changed")
            move = actor(view)
            moves.append(str(MOVES.index(move)))
            scene.step(move)
    row = dict(id=ident, name=r["name"], family=r["family"], status=scene.status.name,
               success=int(scene.status is Status.SUCCESS), steps=scene.steps, moves="".join(moves),
               refuels=scene.refuels, repairs=scene.repairs, member=chosen)
    append(out/"episodes.jsonl", row)
    return row


def paired(table):
    categories, families = Counter(), {}
    for a,b in table:
        assert a["name"] == b["name"] and a["family"] == b["family"]
        tag = f'{a["success"]}{b["success"]}'
        categories[tag] += 1
        families.setdefault(a["family"], Counter())[tag] += 1
    return dict(categories=categories, families=families, union=len(table)-categories["00"],
                A=categories["10"]+categories["11"], B=categories["01"]+categories["11"])


def fit_router(out, arm, weights, table):
    torch.manual_seed(79005)
    net = model(weights)
    # Both arms begin with the same separately seeded routing network.
    torch.manual_seed(79005)
    for layer in net.router:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    torch.nn.init.zeros_(net.router[-1].weight)
    torch.nn.init.zeros_(net.router[-1].bias)
    x = torch.tensor([a["start_features"] for a,_ in table], dtype=torch.float32)
    y = torch.tensor([b["success"] for _,b in table], dtype=torch.float32)
    mask = torch.tensor([a["success"] != b["success"] for a,b in table], dtype=torch.float32)
    opt = torch.optim.Adam(net.router.parameters(), lr=.01)
    losses = []
    for _ in range(100):
        opt.zero_grad()
        logits = net.router(x).flatten()
        per_row = torch.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction="none")
        loss = (per_row*mask).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    target = out/f"{arm}-policy.pt"
    torch.save(net.state_dict(),target)
    dump(out/f"{arm}-fit.json",dict(informative=int(mask.sum()), losses=losses,
                                    weights_sha=sha(target), members_source=sha(weights)))


def execute(phase):
    out = start(phase)
    panel = panels()
    if phase == "CP-DEV":
        maps = rows(DEV)
    else:
        byname = {r["name"]:r for r in rows(TRAIN)}
        maps = [byname[n] for n in panel["selector" if phase=="CP-SEL" else "held"]]
    if phase=="CP00":
        arms = ("initial",)
    else:
        arms = ARMS
    summary = {}
    for arm in arms:
        if phase=="CP00":
            weights = RUN/"CP-LOCK/initial.pt"
            assert sha(weights) == read(weights.parent/"manifest.json")["initial"]
        elif phase=="CP-SEL":
            weights = RUN/f"CP-T/{arm}.pt"
        else:
            weights = RUN/f"CP-SEL/{arm}-policy.pt"
            assert sha(weights) == read(weights.parent/f"{arm}-fit.json")["weights_sha"]
        net = model(weights)
        encoder = PublicEncoder(net.source)
        pairs, routed = [], []
        for r in maps:
            name = r["name"]
            if phase!="CP-DEV":
                pair = [drive(out,f"{arm}-{i}-{name}",r,encoder,net,member=i,shared={})[0] for i in range(2)]
                assert pair[0]["start_features"] == pair[1]["start_features"]
                pairs.append(pair)
            if phase in ("CP-HELD","CP-DEV"):
                one = native_one(out,f"{arm}-router-{name}",r,weights)
                if phase=="CP-HELD":
                    counterpart = pair[one["member"]]
                    assert all(one[k]==counterpart[k] for k in ("moves","steps","status","refuels","repairs"))
                routed.append(one)
                append(out/f"{arm}-routed.jsonl",one)
        summary[arm] = {"weights_sha":sha(weights)}
        if pairs:
            summary[arm].update(paired(pairs))
        if routed:
            family = Counter()
            for item in routed:
                family[item["family"]] += item["success"]
            summary[arm].update(routed=sum(family.values()), routed_families=family, commands=sum(r["steps"] for r in routed),
                         stops=Counter(r["status"] for r in routed), chosen=Counter(r["member"] for r in routed))
        if phase=="CP-SEL":
            fit_router(out,arm,weights,pairs)
    dump(out/"summary.json",summary)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=["CP00","CP-SEL","CP-HELD","CP-DEV"])
    execute(cli.parse_args().phase)
