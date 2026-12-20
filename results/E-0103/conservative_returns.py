"""Проверка консервативной поправки к подготовке весов по реализованным возвратам."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import return_pretraining as original
import leader_transfer
from frontier import probes
from frontier_data import FOLDER
from measure import event, measure, prepared
from policy_impl import Navigator
from protocol import DEV, DONORS, HERE, SEED, course, digest, read
from replay_leader import replay

OUT = HERE / "conservative-returns"
ARMS = {"beta020": 0.2, "beta100": 1.0}


def objective(q, actions, targets, beta):
    executed = q.gather(1, actions[:, None]).squeeze(1)
    regression = F.smooth_l1_loss(executed, targets)
    conservative = (q.logsumexp(1) - executed).mean()
    return regression + beta * conservative, regression, conservative


def registration():
    q = torch.tensor([[2., 4., -1., 0., 3., 1., 0., 0.],
                      [1., -2., 0., 0., 0., 0., 0., 2.]], dtype=torch.float64, requires_grad=True)
    actions = torch.tensor([3, 5])
    targets = torch.tensor([0.75, 0.], dtype=q.dtype)
    plain, reg, penalty = objective(q, actions, targets, 0.)
    reference = F.smooth_l1_loss(q[torch.arange(2), actions], targets)
    torch.testing.assert_close(plain, reference)
    torch.testing.assert_close(penalty, F.cross_entropy(q, actions))
    expected = (q.detach().softmax(1) - F.one_hot(actions, 8)) / len(actions)
    torch.testing.assert_close(torch.autograd.grad(penalty, q)[0], expected)
    result = dict(parent=digest(DONORS["grpo"]), data=digest(original.OUT/"data.json"),
                  control_registration=digest(original.OUT/"registration.json"), device="cuda", seed=SEED,
                  control=[digest(original.OUT/"models"/"achieved"/str(step)/"summary.json") for step in original.STEPS],
                  arms=ARMS, steps=original.STEPS, batch=original.BATCH, lr=1e-4, gamma=original.GAMMA,
                  objective="Huber regression to actual terminal returns plus beta * mean(logsumexp over all raw Q values minus Q of the recorded action).",
                  source="Kumar et al., CQL(H), discrete regularizer in Eq. 4, https://arxiv.org/html/2006.04779v3 . The Bellman target is deliberately replaced with the existing full realized MC target.",
                  matching="48 native and 48 achieved examples. The two NumPy draws match the unregularized achieved-goal branch at every step. Separate fresh Adam per arm.",
                  selection="Eligible if native training holdout wins strictly higher than beta=0 at the same budget and dev exceeds the best unregularized achieved-goal donor (14). Rank by native40, d32, d16, lower budget, lower beta. Give one nominee online GRPO and LLDS G32. Stop immediately for a replay-confirmed native dev>=50.",
                  numeric_check="Zero-beta Huber, logsumexp equivalence to cross-entropy, each of eight gradient entries vs explicit softmax minus one-hot.",
                  drift_sample=digest(original.OUT/"drift-sample.json"), script=digest(Path(__file__)))
    course.register(OUT/"registration.json", result)
    return result


def train(arm, budget, data, ids, held):
    branch = OUT/"models"/arm
    folder = branch/str(budget)
    config = dict(arm=arm, beta=ARMS[arm], budget=budget, registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return prepared(folder,config,replay,25,label="conservative-donor-measured")
    folder.mkdir(parents=True, exist_ok=True)
    course.register(folder/"config.json", config)
    net = Navigator().cuda()
    net.load_state_dict(torch.load(DONORS["grpo"], map_location="cuda", weights_only=True)["state"])
    adam = torch.optim.Adam(net.parameters(), lr=1e-4)
    rng, second = (np.random.default_rng(s) for s in (SEED, SEED+1))
    step = 0
    sums = np.zeros(3, dtype=np.float64)
    state = branch/"state.pt"
    if state.exists():
        ck = torch.load(state, map_location="cpu", weights_only=False)
        assert ck["registration"]==config["registration"] and ck["arm"]==arm
        net.load_state_dict(ck["net"])
        adam.load_state_dict(ck["adam"])
        rng.bit_generator.state, second.bit_generator.state = ck["rng"], ck["second"]
        step, sums = ck["step"], ck["sums"]
        assert step <= budget
    while step < budget:
        idx = np.concatenate((rng.choice(ids[0], original.BATCH//2), second.choice(ids[1], original.BATCH//2)))
        def tensor(name, dtype):
            return torch.as_tensor(data[name][idx], dtype=dtype, device="cuda")
        q = net(tensor("grids", torch.uint8), tensor("geometry", torch.long), tensor("local", torch.float32))
        loss, reg, penalty = objective(q, tensor("action", torch.long), tensor("target", torch.float32), ARMS[arm])
        adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        adam.step()
        sums += torch.stack((loss, reg, penalty)).detach().cpu().double().numpy()
        step += 1
        if step % 256 == 0:
            tmp = state.with_suffix(".tmp")
            torch.save(dict(net=net.state_dict(), adam=adam.state_dict(), rng=rng.bit_generator.state,
                            second=second.bit_generator.state, step=step, sums=sums, arm=arm,
                            registration=config["registration"]), tmp)
            tmp.replace(state)
    weights = folder/"weights.pt"
    net.eval()
    if not weights.exists():
        course.trainer.freeze(net, weights)
    fixed = torch.load(weights, map_location="cuda", weights_only=True)["state"]
    assert all(torch.equal(value, fixed[k]) for k, value in net.state_dict().items())
    with torch.inference_mode():
        point = measure(net, weights, folder)
    probe = probes(folder, weights, held)
    point.update(config=config, adam_updates=step, mean_loss_huber_penalty=(sums/step).tolist(), probe=probe)
    course.register(folder/"summary.json", point)
    return prepared(folder,config,replay,25,label="conservative-donor-measured")


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"module-merge/complete.json").exists() and torch.cuda.is_available()
    registration()
    data = original.load_states()
    data["target"] = original.returns(data["reward"], data["remaining"])
    ids = [np.flatnonzero(data["augmented"]==i) for i in (0,1)]
    held = read(FOLDER/"probe.json")
    candidates = []
    eligible = []
    for step in original.STEPS:
        source=original.OUT/"models"/"achieved"/str(step)
        cfg=dict(arm="achieved",init=digest(original.DONORS["grpo"]),
                 registration=digest(original.OUT/"registration.json"),budget=step)
        control=prepared(source,cfg,replay,24,label="return-donor-measured")
        for arm in ARMS:
            point = train(arm, step, data, ids, held)
            folder = OUT/"models"/arm/str(step)
            if point["dev"] >= 25:
                torch.set_num_threads(1)
                with torch.inference_mode():
                    proof = replay(folder)
                if point["dev"] >= 50:
                    assert proof["dev"]==point["dev"] and proof["n"]==100 and proof["bank"]==digest(DEV)
                    course.register(HERE/"verified-target.json", dict(**proof, source="conservative MC donor", folder=folder.relative_to(HERE).as_posix()))
                    return
            scores = {level: point["probe"][level]["wins"] for level in ("native", "d32", "d16")}
            row = dict(arm=arm, updates=step, dev=point["dev"], stage=point["stage"], **scores, weights=point["weights"])
            candidates.append(row)
            if row["native"] > control["probe"]["native"]["wins"] and row["dev"] > 14:
                eligible.append(row)
    del data
    winner = max(eligible, key=lambda x:(x["native"], x["d32"], x["d16"], -x["updates"], -ARMS[x["arm"]]), default=None)
    course.register(OUT/"results.json", dict(candidates=candidates, nominee=winner, registration=digest(OUT/"registration.json")))
    if winner is None:
        course.register(OUT/"complete.json", dict(results=digest(OUT/"results.json"), reason="No candidate exceeded both controls"))
        return
    folder = OUT/"models"/winner["arm"]/str(winner["updates"])
    reg = dict(origin="conservative-mc", parent=folder.relative_to(HERE).as_posix(), weights=winner["weights"],
               variants=["grpo","llds"], group=32, seed=SEED, device="cuda", results=digest(OUT/"results.json"),
               online=digest(HERE/"leader_transfer.py"))
    course.register(OUT/"nomination.json", reg)
    with patch.object(leader_transfer,"ORIGIN",reg["origin"]), patch.object(leader_transfer,"OUT",OUT/"transfer"), patch.object(leader_transfer,"PARENT",folder), patch.object(leader_transfer,"nominate",return_value=reg):
        leader_transfer.main()
    if not (HERE/"verified-target.json").exists():
        course.register(OUT/"complete.json", dict(results=digest(OUT/"results.json"), online=digest(OUT/"transfer/complete.json")))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--register"]:
        registration()
    else:
        main()
