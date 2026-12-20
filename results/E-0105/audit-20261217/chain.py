"""Сверка происхождения, оценок, параметров и учебных примеров. Только CPU."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from evidence import B, BROKEN, D, F, L, Q, R, V, W, checked, digest, events, point, publish, read

import torch
import protocol  # paths used in the original checkpoint format
from block_restore import initial_weights, load_state

torch.set_num_threads(1)
REG = read(B/"registration.json")
DEVICE = {key: REG[key] for key in ("torch", "gpu", "cuda")}
HIST = read(F/"phase-code-revision.json")
MODELS = {}
KERNELS = {f"layers.{j}.weight" for j in range(3)}


def field(path, key):
    value = read(path)
    for part in key.split("."):
        value = value[part]
    return value


def tensors(file):
    return torch.load(file, map_location="cpu", weights_only=True)["state"]


def diff(new, old):
    assert set(new) == set(old)
    return {name: n for name in new if (n := (new[name] != old[name]).sum().item())}


def verify_prep(v, cfg):
    source = D/v["reference"]
    spec = read(source)
    assert spec["device"] == "cuda"
    if "arm_registration" in v:
        source = checked(D/v["arm_registration"], v["arm_sha"])
    assert cfg["registration"] == digest(source)
    driver = v["driver"]
    if spec["driver"] == digest(F/driver):
        return "registered"
    for table in ("code", "archived_code"):
        item = HIST[table].get(driver)
        if item and item["before"] == spec["driver"] and item["after"] == digest(F/driver):
            return "revision/" + table
    raise AssertionError(driver)


def verify_run(folder, parent):
    cfg = read(folder/"config.json")
    assert cfg["initial"] == W[parent]["sha256"], folder
    assert all(cfg[k] == v for k, v in DEVICE.items()), folder
    assert cfg["registration"] == L["inputs"]["results/E-0103/registration.json"]
    assert cfg["method_implementation"] == digest(F/"objectives.py")
    bank = "family-frontier/train.json" if "planned_groups" in cfg["config"] else "train-pools.json"
    assert cfg["inputs"] == L["scratch"]["sources"]["results/E-0103/"+bank], folder
    if "planned_groups" in cfg["config"]:
        assert cfg["inputs"] == cfg["config"]["family_bank"]
    assert cfg["config"]["budget"] == int(folder.name)


def rides(folder, expected=None):
    rows = read(folder/"rides.json")
    table = {r["name"]: r for r in rows}
    assert len(rows) == len(table) == 100
    assert all(r["steps"] == len(r["commands"]) and r["success"] == (r["status"] == "SUCCESS") for r in rows)
    stats = dict(success=sum(r["success"] for r in rows), steps=sum(r["steps"] for r in rows),
                 tape=digest(folder/"rides.json"))
    if expected is not None:
        assert stats["success"] == expected
    return table, stats


def trace_chain():
    nodes = {}
    branch_latest = {}
    for e in events():
        if e["event"] == "measured":
            branch_latest[(F/e["folder"]).parent] = e["commands"]
    for path, code in {**L["inputs"], **L["scratch"]["sources"]}.items():
        checked(D/path, code)
    for path, code in REG["archived_blocks"].items():
        checked(R/"E-0101"/path, code)
    assert read(F/"registration.json")["donors"]["grpo"] == W["B12"]["sha256"]
    assert REG["seed"] == 95002 and REG["arms"][0] == "scratch"
    assert REG["sources"]["results/E-0095/learning.py"] == digest(R/"E-0095/learning.py")
    for item in L["training_dependencies"]:
        ref = checked(F/item["file"], item["sha"])
        assert field(ref, item["field"]) == W[item["source"]]["sha256"]
    updates = 0
    for k, v in W.items():
        path = checked(D/v["path"], v["sha256"])
        data = tensors(path)
        assert initial_weights(data) == v["tensors"]
        assert all(torch.isfinite(t).all() for t in data.values())
        folder = path.parent
        parent = v["parent"]
        r = nodes[k] = dict(path=v["path"], weight=v["sha256"], parent=parent,
                            conv_digest=initial_weights({n:t for n,t in data.items() if n.startswith("layers.")}))
        MODELS[k] = data
        if not parent:
            assert k == "B00" and v["sha256"] == L["scratch"]["initial"]
            continue
        r["changes"] = delta = diff(data, MODELS[parent])
        r["conv_backward_exposure"] = KERNELS.issubset(delta)
        if not r["conv_backward_exposure"]:
            assert delta and all(n.startswith("head.") for n in delta)
            assert r["conv_digest"] == nodes["R40"]["conv_digest"]
        if "driver" not in v:
            i = int(k[1:])
            assert parent == f"B{i-1:02}"
            info = L["scratch"]["blocks"][i-1]
            plan = read(folder/"plan.json")
            result = read(folder/"train-result.json")
            assert plan["initial_updates"] == updates and plan["seed"] == info["seed"]
            assert info["sha"] == v["sha256"] == result["sha256"]
            updates += result["updates"]
            state = load_state(folder/"state.pt.gz")
            assert state["updates"] == updates and initial_weights(state["weights"]) == v["tensors"]
            assert len(state["optimizer"]["state"]) == 10
            r.update(updates=result["updates"], seed=plan["seed"])
            continue
        assert len(delta) == v["different_tensors"]
        ref = checked(D/v["reference"], v["reference_sha"])
        assert field(ref, v["field"]) == W[parent]["sha256"]
        cfg = read(checked(folder/"config.json", v["config"]))
        assert read(folder/"summary.json")["weights"] == v["sha256"]
        r.update(phase=v["phase"], driver=v["driver"], config=v["config"], dev=rides(folder/"dev", v["dev"])[1])
        if "track" not in v:
            r["trainer"] = verify_prep(v, cfg)
            r["budget"] = v["budget"]
            continue
        previous = MODELS[parent]
        r["budgets"] = []
        for b, score, code in v["track"]:
            p = folder.parent/str(b)
            verify_run(p, parent)
            step = read(p/"summary.json")
            assert step["dev"] == score and step["weights"] == code
            current = tensors(checked(p/"weights.pt", code))
            changes = diff(current, previous)
            assert KERNELS.issubset(changes) == r["conv_backward_exposure"]
            r["budgets"].append(dict(budget=b, dev=score, weight=code, commands=step["commands"]))
            previous = current
        assert v["track"][-1][2] == v["sha256"]
        r.update(updates=v["updates"], commands=v["commands"], latest_commands=branch_latest[folder.parent])
    assert len(nodes) == 55
    return nodes


def frozen():
    dev_path = R/"E-0018/data/dev.jsonl"
    labels = {"RN49": "parent176", "U46": "donor181", "E50": "east128", **{k:k for k in Q["points"]}}
    checks = {a[1]: a for a in Q["policy_comparison"]["by_set"] if a[0] == 103}
    leaders = {v["name"]: v for v in Q["E0103"]["leaders"]}
    comparison = {}
    routes = {}
    for k, alias in labels.items():
        folder = point(k)
        stats = comparison[k] = {}
        for split in ("dev", "stage"):
            records, metrics = rides(folder/split)
            reviewed = checks[f"{alias}/{split}"]
            assert reviewed[2:5] == [100, metrics["steps"], metrics["success"]]
            stats[split] = metrics
            if split == "dev":
                routes[k] = records
            else:
                metrics["qualified"] = sum(r["qualified"] for r in records.values())
            if k in leaders:
                assert metrics["tape"] == leaders[k][split+"_records"]
                assert W[k]["sha256"] == leaders[k]["sha"]
        if k in leaders:
            proof = read(folder/"dev-native-cpu-replay.json")
            assert proof["all_records_equal"] and proof["weights"] == W[k]["sha256"]
            assert proof["bank"] == digest(dev_path) and proof["tape"] == stats["dev"]["tape"]
            assert proof["commands"] == stats["dev"]["steps"] and proof["dev"] == stats["dev"]["success"]
            stats["win_types_from_review"] = leaders[k]["wins"]
    target = read(F/"verified-target.json")
    assert target["weights"] == W["M1"]["sha256"] and target["tape"] == comparison["M1"]["dev"]["tape"]
    assert comparison["M1"]["dev"] == comparison["E50"]["dev"]
    assert comparison["M1"]["stage"] == comparison["E50"]["stage"]
    delta = MODELS["M1"]["head.0.weight"] != MODELS["E50"]["head.0.weight"]
    assert delta.sum().item() == delta[:,623].sum().item() == 120
    before, after = routes["RN49"], routes["E50"]
    changed = dict(first=sum(row["commands"][0] != before[name]["commands"][0] for name,row in after.items()),
                   gained=[n for n in after if after[n]["success"] and not before[n]["success"]],
                   lost=[n for n in after if before[n]["success"] and not after[n]["success"]])
    assert changed["first"] == 10 and len(changed["gained"]) == 2 and len(changed["lost"]) == 1
    return dict(records=comparison, RN49_to_E50=changed, M1_column=623,
                B12=rides(B/"scratch/dev", 23)[1])


def examples():
    origin = F/"native-exposure"
    best = read(origin/"success-inventory.json")["best"]
    archive = read(origin/"through-registered.json")["branches"]
    by_branch = defaultdict(dict)
    for task, row in best.items():
        by_branch[row["source_branch"]][task] = row
    assert {k:len(v) for k,v in by_branch.items()} == L["ppo_exclusion"]["source_counts"]
    elite = F/"elite-initialization"
    assert read(elite/"data-registration.json")["archive"] == digest(origin/"success-inventory.json")
    table = read(checked(elite/"data.json", field(elite/"registration.json", "data")))
    assert table["registration"] == digest(elite/"data-registration.json")
    assert sorted(best) == [t for shard in table["shards"] for t in shard["ids"]]
    for i, shard in enumerate(table["shards"]):
        checked(elite/f"data/{i:02}.npz", shard["sha"])
    sources = {}
    for name in sorted(by_branch):
        branch = F/"runs"/name
        info = archive[name]
        folder = branch/str(info["budget"])
        summary = read(folder/"summary.json")
        assert summary["groups"] == info["all_groups"]
        verify_run(folder, "B12")
        changed = diff(tensors(checked(folder/"weights.pt",summary["weights"])), MODELS["B12"])
        assert KERNELS.issubset(changed)
        pending = dict(by_branch[name])
        h = sha256()
        cumulative = 0
        with (branch/"groups.jsonl").open("rb") as stream:
            for i in range(1, info["all_groups"]+1):
                line = stream.readline()
                h.update(line)
                row = json.loads(line)
                cumulative += sum(r["steps"] for r in row["rides"])
                assert row["group"] == i and row["commands"] == cumulative
                match = pending.get(row["task"])
                if match and match["source_group"] == i:
                    output = row["rides"][match["source_ride"]]
                    assert output["success"] and all(match[key] == v for key,v in output.items())
                    del pending[row["task"]]
        assert not pending and h.hexdigest() == info["tape_prefix"]
        assert cumulative == summary["commands"] == info["all_commands"]
        sources[name] = dict(chosen=len(by_branch[name]), cutoff=info["budget"], prefix=h.hexdigest(),
                             groups=summary["groups"], commands=cumulative, branch_weights=summary["weights"],
                             last_used_group=max(r["source_group"] for r in by_branch[name].values()))
    return dict(trajectories=len(best), shards=len(table["shards"]), branches=sources)


def earlier_replay():
    root = F/"recovery-distance-20261211"
    spec = read(root/"replica-registration.json")
    proof = read(checked(root/"replay-discrepancy.json", spec["discrepancy"]))
    adopted = read(root/"adopted.json")
    first = F/"runs"/BROKEN
    second = F/"runs"/(BROKEN+"-r2")
    old, new = [read(f/"65536/config.json") for f in (first, second)]
    assert new["config"].pop("replicate") == "recovery-control-r2" and new == old
    assert new["initial"] == W["B12"]["sha256"]
    tape = checked(root/"matched-replay/groups.jsonl", adopted["tape"]).read_bytes()
    checked(root/"matched-replay/state.pt", adopted["state"])
    assert (second/"groups.jsonl").read_bytes().startswith(tape)
    a = [json.loads(v) for v in (first/"groups.jsonl").read_bytes().splitlines()]
    b = [json.loads(v) for v in tape.splitlines()]
    assert len(b) == adopted["groups"] and b[-1]["commands"] == adopted["commands"]
    assert a[-1]["commands"] == spec["loss_of_state_after_commands"]
    loss = next(j+1 for j,(x,y) in enumerate(zip(a,b)) if x["mean_loss"] != y["mean_loss"])
    group = next(j+1 for j,(x,y) in enumerate(zip(a,b)) if x["rides"] != y["rides"])
    assert loss == proof["first_numerical_difference"]["group"]
    assert group == proof["first_ride_difference"]["group"]
    common = []
    for value in spec["original_credits"]:
        left, right = [f/str(value) for f in (first, second)]
        scores = []
        for f in [left, right]:
            summary = read(f/"summary.json")
            checked(f/"weights.pt", summary["weights"])
            scores.append(rides(f/"dev", summary["dev"])[1]["success"])
        common.append(dict(threshold=value, scores=scores))
    return dict(original=BROKEN, replica=second.name, first_different_loss=loss, group=group,
                last_recorded=a[-1]["commands"], last_group=len(a), compared=common, adoption=adopted)


if __name__ == "__main__":
    nodes = trace_chain()
    evaluations = frozen()
    print("changed all kernels", [k for k,v in nodes.items() if v.get("conv_backward_exposure")])
    print("earlier budgets", [k for k,v in nodes.items() if v.get("commands") != v.get("latest_commands")])
    sources = examples()
    result = dict(lineage=digest(V/"lineage.json"), device=DEVICE, historical_determinism_flags="not logged",
                  nodes=nodes, dependencies=len(L["training_dependencies"]), scores=evaluations,
                  native_bank=sources, fixed=earlier_replay())
    print("native", sources["trajectories"], len(sources["branches"]), result["fixed"])
    publish("chain.json", result, __file__)
