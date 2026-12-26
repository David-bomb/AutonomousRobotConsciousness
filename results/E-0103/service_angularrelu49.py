"""Добавочные угловые признаки через восемь внутренних ReLU существующего Navigator."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch

from protocol import HERE, SEED, course, digest, read
from frontier_data import FOLDER
from service_radial47 import policy, score, design, COLUMNS, ONLINE
from service_linear48 import collapse
from service_reludose49 import ACTOR, TAG, UNITS, DATA, verified, selection
from service_merge48 import greedy
from service_skills46_training import service
import service_head_training as head
import service_skillshift48 as core
import service_compact48 as compact

OUT = HERE / "angularrelu49"
PREVIOUS = "lessonclean49"
STEPS = (4, 16, 64)
LR = .001
TEMPERATURE = .025
LIMIT = .06
GATE = 2.5
MODES = {"wide": (1., 1.), "raise": (1., .01), "lower": (-1., .01)}
ARMS = {kind+feature+mode: (kind, feature, mode)
        for kind in ("full", "rescue") for feature in ("near", "joint") for mode in MODES}
SOURCES = ("service_radial47", "service_linear48", "service_merge48", "service_reludose49",
           "service_post176", "service_post49", "service_post48", "service_skillshift48",
           "service_compact48", "service_head_training", "service_window_training",
           "service_skills46_training", "service_lesson48", "own_grpo_transfer",
           "pooled_groups", "objectives", "night")


def register():
    spec = dict(driver=digest(Path(__file__)), device="cuda", seed=SEED, weights=digest(ACTOR/"weights.pt"),
        code={f+".py": digest(HERE/(f+".py")) for f in SOURCES},
        baseline=digest(DATA/TAG/"result.json"), train=digest(FOLDER/"train.json"), held=digest(FOLDER/"probe.json"),
        skills_val=digest(core.SKILLS/"validation.json"), steps=STEPS, lr=LR, temp_prepare=TEMPERATURE,
        units=UNITS, columns_prepare=COLUMNS, gate=GATE, limit=LIMIT, arms=ARMS, modes=MODES,
        columns=core.ONLINE_COLS, T=.25, G=4, starts=16, online=ONLINE, online_lr=.000025, epochs=2,
        design="From eachnativefull 49, phase 176. Use measured train continuations of that same actor. "
               "Fold 16 nearly affine units to eight as in phase 208. In the released 8 units train an "
               "angle-tied correction per movement. Near: wall, fuel, repair. Joint: add floor, goal and "
               "previous command. Compare linear response vs rectified lower / upper bound at 0.01 "
               "with identical initial gradients. Start step off. No inference-time changes. Compare "
               "all known one-deviation wins vs wins on losses only, with original wins in both. "
               "Keep all 16-step points, direct, fold and every other point reaching at least 50. "
               "Continue GRPO, second seed on direct and best over 48. Stop only on verified target.")
    course.register(OUT/"registration.json", spec)


def features():
    joint = design("joint")
    # Two goal coefficients, then five angular bins for each of wall, floor, F, R and previous command.
    near = joint[:, :, [*range(2, 7), *range(12, 22)]]
    assert joint.shape == (8, 42, 27) and near.shape == (8, 42, 15)
    return dict(near=near, joint=joint)


def start(device):
    net = policy(ACTOR/"weights.pt", device).requires_grad_(False)
    assert collapse(net, UNITS) == list(UNITS[8:])
    return net


def data(device):
    cache, (action, begin, reward), rescue = verified(TAG)
    x = cache["head"].to(device)
    first = cache["step"].to(device) == 0
    assert x.shape == (44680, 627) and torch.equal(x[:, 623] == 1, first)
    fold = start(device)
    q = fold.head(x)
    a = action.to(device)
    assert torch.equal(q.argmax(1), a)
    assert int(first.sum()) == 960 and int(cache["won"].sum()) == 20379
    mats = {k: v.to(device) for k, v in features().items()}
    assert not x[:, COLUMNS].isnan().any()
    v = x[:, COLUMNS]
    for matrix in mats.values():
        upper = (v.abs() @ matrix.abs().sum(-1).T).amax().item() * LIMIT
        assert upper < .9
    return dict(x=x, local=v, first=first, q=q, a=a, i=cache["index"].to(device), b=begin.to(device),
                full=reward.to(device), rescue=rescue.to(device), mats=mats)


def coefficients(z, arm, p):
    _, group, mode = ARMS[arm]
    sign, bias = MODES[mode]
    return (z["mats"][group] @ (LIMIT * torch.tanh(p/LIMIT))) * sign, sign, bias


def predict(z, arm, p):
    matrix, sign, bias = coefficients(z, arm, p)
    extra = z["local"] @ matrix.T + bias - GATE * z["x"][:, 623:624]
    return z["q"] + sign * extra.relu()


def objective(z, arm, p):
    return -score(predict(z, arm, p), z["a"], z["b"], z[ARMS[arm][0]], temp=TEMPERATURE)


@torch.no_grad()
def export(z, arm, p):
    net = start(p.device)
    hidden, _, final = net.head
    spare = list(UNITS[8:])
    matrix, sign, bias = coefficients(z, arm, p)
    hidden.weight[torch.tensor(spare, device=p.device)[:, None], COLUMNS] = matrix
    hidden.bias[spare] = bias
    hidden.weight[spare, 623] = -GATE
    final.weight[:, spare] = torch.eye(8, device=p.device) * sign
    assert not hidden(z["x"][z["first"]])[:, spare].relu().any()
    return net


def init(z, arm):
    return z["q"].new_zeros(z["mats"][ARMS[arm][1]].size(-1))


@torch.no_grad()
def measure(z, q):
    a, idx, r = z["a"], z["i"], z["full"]
    base = greedy(z["q"], a, idx, r) > 0
    new = greedy(q, a, idx, r) > 0
    changed = q.argmax(1) != a
    assert not changed[z["first"]].any() and int(base.sum()) == 389
    return dict(estimated=int(new.sum()), plus=int((new & ~base).sum()), minus=int((base & ~new).sum()),
                changed=int(changed.sum()), wins_changed=int(changed[base[idx]].sum()))


def check():
    torch.set_num_threads(1)
    assert read(ACTOR/"dev-native-cpu-replay.json")["weights"] == digest(ACTOR/"weights.pt")
    z = data("cpu")
    assert selection(policy(ACTOR/"weights.pt", "cpu"), z["x"]) == UNITS
    results, refs = {}, {}
    for arm, (kind, inputs, mode) in ARMS.items():
        p = init(z, arm).requires_grad_(True)
        loss = objective(z, arm, p)
        loss.backward()
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
        key = (kind, inputs)
        if key in refs:
            assert torch.allclose(refs[key], p.grad, atol=2.e-5, rtol=2.e-4)
        else:
            refs[key] = p.grad
        with torch.no_grad():
            assert torch.equal(predict(z, arm, p).argmax(1), z["a"])
            move = -.001*p.grad/p.grad.norm()
            new = objective(z, arm, move)
            assert new < loss
            probe = .1*torch.arange(p.numel()).float().cos()
            q = export(z, arm, probe).head(z["x"])
            diff = (q-predict(z, arm, probe)).abs().max()
            assert diff < 2.e-5
            measure(z, q)
            results[arm] = dict(start=float(loss), next=float(new), norm=float(p.grad.norm()), error=float(diff))
    register()
    course.register(OUT/"check.json", dict(registration=digest(OUT/"registration.json"),
        observations=len(z["q"]), tests=results, original=measure(z, z["q"])))
    print("Verified", len(results), "variants,", len(refs), "matched gradients")


def point(z, arm, n):
    path = OUT/arm/str(n)
    cfg = dict(arm=arm, budget=n, registration=digest(OUT/"registration.json"))
    if (path/"summary.json").exists():
        return head.cached(path,cfg)
    course.register(path/"config.json", cfg)
    if n:
        p = init(z, arm)
        with patch.object(compact, "OUT", OUT):
            value = compact.fit(arm, path, [p], lambda v: objective(z, arm, v), LR, n)
        net = export(z, arm, p.detach())
        q = net.head(z["x"])
        assert torch.allclose(q, predict(z, arm, p.detach()), atol=2.e-5, rtol=0.)
        course.register(path/"fit.json", dict(loss=value, after=measure(z, q), params=p.detach().cpu().tolist()))
    else:
        net = policy(ACTOR/"weights.pt", "cuda").requires_grad_(False) if arm == "direct" else start("cuda")
    s = head.evaluate(net, path, cfg)
    if arm == "direct":
        assert read(path/"dev/rides.json") == read(ACTOR/"dev/rides.json")
    return s


def nominate():
    z = data("cuda")
    points = []
    for arm, n in [("direct", 0), ("fold", 0)] + [(k, b) for b in STEPS for k in ARMS]:
        s = point(z, arm, n)
        points.append(dict(arm=arm, step=n, weights=s["weights"], dev=s["dev"], stage=s["stage"],
            **service(OUT/arm/str(n)), **{k: s["probe"][k]["wins"] for k in ("native", "d32", "d16")}))
    picks = {f"{OUT.name}-{p['arm']}-{p['step']}": p for p in points if p["step"] in (0, 16) or p["dev"] >= 50}
    course.register(OUT/"nominations.json", dict(points=points, nominees=picks))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif not sys.argv[1:]:
        with patch.multiple(core, OUT=OUT, PREVIOUS=PREVIOUS, register=register, nominate=nominate):
            core.main()
    else:
        raise SystemExit("Use --check or no arguments")
