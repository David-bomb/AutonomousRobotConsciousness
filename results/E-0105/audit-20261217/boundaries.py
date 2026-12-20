"""Границы переноса и проверка событий повторного старта по сохранённым данным."""
from collections import Counter
import json
from evidence import B, BROKEN, C, E, F, OUT, R, W, checked, digest, events, point, publish, read
from chain import KERNELS, DEVICE, diff, initial_weights, tensors, rides
import torch

A = R/"E-0101"


def series(start, folders):
    old = tensors(start)
    rows = []
    for folder in folders:
        path = folder/"weights.pt"
        new = tensors(path)
        delta = diff(new,old)
        rows.append(dict(folder=folder.relative_to(R).as_posix(), weights=digest(path),
                         kernel_changes={k:delta.get(k,0) for k in sorted(KERNELS)}))
        old = new
    return rows


def adjacent():
    original = R/"E-0100/block-006/weights.pt"
    mixed = A/"grpo-mixed-low"
    comp = A/"grpo-mixed-normal"
    adaptive = A/"grpo-adaptive-distance"
    for folder in (mixed,comp):
        cfg = read(folder/"config.json")
        assert cfg["initial"] == digest(original) and cfg["device"] == DEVICE["gpu"]
    donor = read(adaptive/"config.json")
    assert donor["weights"] == read(mixed/"result.json")["sha256"]
    checked(A/donor["parent"], donor["weights"])
    assert not diff(tensors(original),tensors(B/"sarsa/initial.pt"))
    assert read(B/"registration.json")["archived_blocks"] == read(C/"registration.json")["plans"]
    learning = "results/E-0095/learning.py"
    assert read(C/"registration.json")["sources"][learning] == read(B/"registration.json")["sources"][learning]
    for folder in (C, E/"A/scratch", E/"B/scratch"):
        checked(folder/"initial.pt", W["B00"]["sha256"])
    runs = {f.name:series(original,sorted(f.glob("b0*"))) for f in (mixed,comp)}
    runs["adaptive-distance"] = series(A/donor["parent"], sorted(adaptive.glob("b0*")))
    runs["scratch"] = series(B/"scratch/initial.pt", [point(f"B{i:02}") for i in range(1,13)])
    runs["sarsa-init"] = series(B/"sarsa/initial.pt", [B/f"sarsa/b{i:02}" for i in range(1,13)])
    runs["common"] = series(C/"initial.pt", [C/f"common/b{i:02}" for i in range(1,7)])
    results = {}
    for arm in ("frozen", "adaptive"):
        runs[arm] = series(C/"common/b06/weights.pt", [C/f"{arm}/b{i:02}" for i in range(7,13)])
        results[arm] = rides(C/arm/"dev")[1]
        assert results[arm]["tape"] == read(C/"verification.json")["dev"][arm]
    for name in ("A","B"):
        scratch = E/name/"scratch"
        runs[name] = series(scratch/"initial.pt", [scratch/f"b{i:02}" for i in range(1,13)])
        results[name] = rides(scratch/"dev",6)[1]
        assert results[name]["tape"] == read(E/"verified.json")["dev"]["tape"]
    assert [len(v) for v in runs.values()] == [5,5,7,12,12,6,6,6,12,12]
    results["E102scratch"] = rides(B/"scratch/dev",23)[1]
    results["E102sarsa"] = rides(B/"sarsa/dev",15)[1]
    return dict(blocks=runs, dev=results)


def transfer():
    folder = F/"achieved-elite"
    config = read(checked(folder/"registration.json",W["A26"]["reference_sha"]))
    state = checked(point("W28").parent/"state.pt",config["start_state"])
    warm = torch.load(state,map_location="cpu",weights_only=True)
    assert warm["step"] == config["start_updates"] == 8192
    assert initial_weights(warm["net"]) == W["W28"]["tensors"]
    assert len(warm["adam"]["state"]) == 10 and all(int(v["step"]) == 8192 for v in warm["adam"]["state"].values())
    source = read(F/"achieved-goals/inventory-registration.json")
    data = read(checked(folder/"data-registration.json",config["data_registration"]))
    receipt = read(checked(folder/"data.json",read(point("A26").parents[2]/"registration.json")["data"]))
    assert receipt["registration"] == config["data_registration"]
    assert source["source"] == BROKEN+"-r2"
    assert source["tape"] == data["source"] == digest(F/"runs"/source["source"]/"groups.jsonl")
    assert len(data["tasks"]) == config["source_positive_tasks"] == 1865
    return dict(W28_adam=digest(state), step=warm["step"], branch=source["source"], tape=source["tape"],
                additional_tasks=len(data["tasks"]), registered_data=digest(folder/"data.json"))


def starts():
    inv = read(OUT/"inventory.json")["online"]
    names = {r["folder"] for r in events() if r["event"] == "train-start"}
    assert len(names) == inv["branches"]
    remaining = [p for name in names for p in (F/name).glob("uncredited*")]
    tail, = remaining
    details = {}
    for key, info in inv["extra_starts"].items():
        if key == "runs/"+BROKEN:
            continue
        budgets = Counter(n for n, _ in info["starts"])
        repeat, = [b for b,n in budgets.items() if n>1]
        _, boundary = [i for i in info["starts"] if i[0] == repeat][-1]
        parent = F/key
        folder = parent/str(repeat)
        measured = read(folder/"summary.json")
        checked(folder/"weights.pt",measured["weights"])
        groups = [json.loads(v) for v in (parent/"groups.jsonl").read_bytes().splitlines()]
        row, = [r for r in groups if r["commands"] == boundary]
        i = row["group"]
        assert groups[i-1] == row and measured["commands"] >= boundary
        record = details[key] = dict(threshold=repeat, resumed_at=boundary, boundary_group=i,
                                     closed_at=measured["commands"], later_commands=measured["commands"]-boundary)
        if tail.parent == parent:
            before = [json.loads(v) for v in tail.read_bytes().splitlines()]
            after = groups[i:i+len(before)]
            changes = []
            for a,b in zip(before,after,strict=True):
                assert a["group"] == b["group"] and a["rides"] == b["rides"]
                for k in a.keys()|b.keys():
                    if a[k] != b[k]:
                        changes.append(dict(group=a["group"],field=k,former=a[k],credited=b[k]))
            assert len(changes)==1 and changes[0]["field"]=="mean_loss"
            record.update(uncredited=tail.name, sha=digest(tail), identical_rides=sum(len(r["rides"]) for r in before),
                          groups=len(before), changes=changes)
    return details


if __name__ == "__main__":
    measures = adjacent()
    print("No changes", [b["folder"] for items in measures["blocks"].values()
                          for b in items if not all(b["kernel_changes"].values())])
    evidence = dict(related=measures, A26=transfer(), repeated_starts=starts())
    print(evidence["repeated_starts"])
    assert not torch.cuda.is_initialized()
    publish("boundaries.json",evidence,__file__)
