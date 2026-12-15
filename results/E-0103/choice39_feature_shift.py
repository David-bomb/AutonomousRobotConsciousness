"""Вклад входов головы в изменение оценок после обучения на развилках."""
from math import comb
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from early_family39 import LEADER
from leader39_choice_pack import OUT as FORKS
from protocol import HERE, course, digest, read
from repeated_ride_training import PackedGrids
from train_policy_drift import network

OUT = HERE/"choice39-feature-shift"
LABELS = ("regions", "agent", "local", "head")
PAIRS = (("source", "prior-native"), ("source", "margin-native"),
         ("prior-native", "margin-native"), ("prior-rotated", "margin-rotated"),
         ("prior-rotated", "hard-rotated"))


def activations(folder, inputs):
    net = network(folder/"weights.pt")
    hidden, scores = [], []

    def capture(layer, args):
        hidden.append(args[0].double())

    hook = net.head[0].register_forward_pre_hook(capture)
    for i in range(0, len(inputs[0]), 32):
        scores.append(net(*(x[i:i+32] for x in inputs)))
    hook.remove()
    x = torch.cat(hidden)
    layer, _, out = net.head.double()
    parts = [linear(x[:, s], layer.weight[:, s]) for s in (slice(512), slice(512, 544), slice(544, 627))]
    reference = torch.cat(scores).double() / .25
    full = out(torch.relu(sum(parts) + layer.bias)) / .25
    assert x.shape[1] == 627 and (full-reference).abs().max() < .0001
    assert torch.equal(full.argmax(1), reference.argmax(1))
    return parts, layer.bias, out, reference


def decompose(a, b, good, bad):
    scores = {}
    ix = torch.arange(len(good))
    for mask in range(16):
        bias, head = (b if mask & 8 else a)[1:3]
        hidden = sum((b if mask & (1 << j) else a)[0][j] for j in range(3)) + bias
        values = head(torch.relu(hidden)) / .25
        scores[mask] = values[ix, good] - values[ix, bad]
    parts = []
    for j in range(4):
        bit = 1 << j
        parts.append(sum((scores[m | bit] - scores[m]) / (4 * comb(3, m.bit_count()))
                         for m in range(16) if not m & bit))
    target = scores[15] - scores[0]
    assert (sum(parts) - target).abs().max() < 1e-10
    return target, parts


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    data = read(FORKS/"data.json")
    path = FORKS/"native-states.npz"
    assert data["file"] == digest(path)
    folders = {k:FORKS/k/"models/warm/2048" for k in sorted({k for pair in PAIRS for k in pair} - {"source"})}
    folders["source"] = LEADER
    weights = {k:digest(f/"weights.pt") for k, f in folders.items()}
    assert all(weights[k] == read(f/"summary.json")["weights"] for k, f in folders.items())
    spec = dict(code=digest(Path(__file__)), weights=weights, data=digest(FORKS/"data.json"),
                pairs=PAIRS, blocks=LABELS, design=(
        "Evaluate eight physically verified views for each of the 301 original train decisions. "
        "For the logit difference (winning minus losing action) / .25 compare exact changes with "
        "the mean marginal change over all 24 orders of replacing four blocks. Each input block "
        "includes its own model's features and its corresponding first-layer weights. Head includes "
        "first bias and the output affine map. CNN weights are shared upstream, so this attributes "
        "changes at the head inputs, not independent causal effects of CNN parameters. No hybrid "
        "policy plays a ride. Native-only training arms have not seen these seven extra orientations "
        "as paired correction examples. Relative to matched prior, consider a restricted update when "
        "native argmax gain exceeds mean gain on the seven variants by >=20 percentage points "
        "and regions carry >=50 percent of the signed mean native logit shift on helpful decisions."))
    course.register(OUT/"registration.json", spec)
    with np.load(path, allow_pickle=False) as archive:
        inputs = (torch.from_numpy(PackedGrids(archive["packed_grid"])[:]),
                  torch.from_numpy(archive["geometry"]).long(), torch.from_numpy(archive["local"]))
        good, bad = (torch.from_numpy(archive[k]).long() for k in ("winner", "loser"))
        prior = torch.from_numpy(archive["prior"])
    helpful = torch.tensor([p["helpful"] for p in data["parents"]]).repeat_interleave(8)
    native = torch.arange(len(good)) % 8 == 0
    assert int((helpful & native).sum()) == 138 and int((~helpful & native).sum()) == 163
    models = {}
    for key, folder in folders.items():
        if (HERE/"verified-target.json").exists():
            return
        models[key] = activations(folder, inputs)
    assert (models["source"][3].softmax(1) - prior).abs().max() < 1e-5
    results = {}
    for left, right in PAIRS:
        a, b = models[left], models[right]
        delta, parts = decompose(a, b, good, bad)
        report = {}
        for role, cases in (("helpful", helpful), ("protective", ~helpful)):
            for kind, selection in (("native", native), ("other", ~native)):
                mask = selection & cases
                hits = [int((v[3].argmax(1)[mask] == good[mask]).sum()) for v in (a, b)]
                report[role+"-"+kind] = dict(n=int(mask.sum()), before=hits[0], after=hits[1],
                        gain=(hits[1]-hits[0])/int(mask.sum()), mean_shift=delta[mask].mean().item(),
                        parts={k:v[mask].mean().item() for k,v in zip(LABELS, parts, strict=True)})
        results[left+"/"+right] = report
        print(left, right, report["helpful-native"], report["helpful-other"], flush=True)
    pair = results["prior-native/margin-native"]
    a, b = pair["helpful-native"], pair["helpful-other"]
    eligible = (a["gain"] - b["gain"] >= .2 and a["mean_shift"] > 0
                and a["parts"]["regions"] >= a["mean_shift"] * .5)
    course.register(OUT/"result.json", dict(registration=digest(OUT/"registration.json"),
                    comparisons=results, restricted_update_eligible=eligible))


if __name__ == "__main__":
    main()
