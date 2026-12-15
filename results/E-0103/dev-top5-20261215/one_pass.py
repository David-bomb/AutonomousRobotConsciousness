"""Один проход замороженной пятёрки. По умолчанию проверяет только локальные веса и протокол."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import json
import sys

from errors import MODEL_IDS, MOVES, SEAL, analyse, level, selected
from freeze import EXP, ROOT, OUT, BANK_NAME, obj, sha, save_once, require

sys.path[:0] = [str(ROOT/"results/E-0018"), str(ROOT/"results/E-0094")]
import torch
from maze.environment import Environment, Status
from policy import BlindView
from policy_impl import Navigator, encode, batch

DEV_DIAGNOSTICS = "e6486f846a7744ac759fcdd4c95a98b8cce0bac67273182aa31e9b0adeb652d2"


def prepare():
    spec = selected()
    require(sha(OUT/"dev-errors.json") == DEV_DIAGNOSTICS, "dev diagnostics")
    require(obj(OUT/"dev-errors.json")["code"] == sha(OUT/"errors.py"), "analysis version")
    require(spec["protocol"]["target_path"] == BANK_NAME == "maze/datasets/diverse-100.jsonl", "scope")
    require(spec["versions"] == {"python": sys.version, **{n:version(n) for n in ("torch","numpy","scipy")}}, "versions")
    require(tuple(BlindView.__slots__) == ("memory","window","position","dx","dy","fuel_distance",
                                         "repair_distance","last_move","moved"), "observations")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(95002)
    models = {}
    for z in spec["checkpoints"]:
        raw = (EXP/z["point"]/"weights.pt").read_bytes()
        require(sha256(raw).hexdigest() == z["weights"], "weights")
        snapshot = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        require(snapshot["encoder"] == "cnn", "encoder")
        net = Navigator("cnn").cpu()
        net.load_state_dict(snapshot["state"], strict=True)
        net.eval().requires_grad_(False)
        require(sum(p.numel() for p in net.parameters()) == 93152, "network size")
        require(all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in net.parameters()), "network parameters")
        models[z["id"]] = net
    require(list(models) == MODEL_IDS, "model order")
    return spec, models


def decide(net, view):
    require(type(view) is BlindView, "blind input")
    scores = net(*batch([encode(view)], "cpu"))
    require(scores.shape == (1, 8) and torch.isfinite(scores).all(), "scores")
    return int(scores.argmax(1).item())


@torch.inference_mode()
def ride(net, lv):
    env = Environment(lv)
    tape = []
    bumps = 0
    while env.status == Status.RUNNING:
        action = decide(net, BlindView.observe(env.view))
        tape.append(str(action))
        env.step(MOVES[action])
        bumps += int(not env.moved)
    require(env.steps == len(tape), "step count")
    return dict(name=lv.title, status=env.status.name, success=int(env.status==Status.SUCCESS),
                steps=env.steps, bumps=bumps, refuels=env.refuels, repairs=env.repairs, commands="".join(tape))


def evaluate(spec, models):
    # Фиксировать источник разрешения можно только после прямого указания владельца.
    permission = OUT/"owner-approval.json"
    require(permission.is_file(), "No recorded direct owner instruction")
    grant = obj(permission)
    require(grant.get("direct_user_instruction") and grant.get("selection")==SEAL and
            grant.get("path")==BANK_NAME and grant.get("rides_per_pair")==1, "permission scope")
    bank_path = ROOT/BANK_NAME
    require(bank_path.resolve(strict=True) == bank_path, "bank path")
    data = bank_path.read_bytes()
    digest = sha256(data).hexdigest()
    require(digest == grant["bank_sha256"] and digest != spec["dev"], "bank identity")
    rows = [json.loads(v) for v in data.splitlines() if v.strip()]
    require(len(rows) == len({row["name"] for row in rows}) == 100, "100 distinct levels")
    levels = [level(row) for row in rows]
    require(all(max(len(lv.grid),len(lv.grid[0])) <= 64 for lv in levels), "input size")
    folder = EXP/"owner-test-top5-20261215"
    folder.mkdir(exist_ok=True)
    registration = folder/"registration.json"
    manifest = dict(selection=SEAL, dev_diagnostics=DEV_DIAGNOSTICS, runner=sha(Path(__file__)),
                    permission=sha(permission), bank=digest, protocol=spec["protocol"],
                    weights={z["id"]:z["weights"] for z in spec["checkpoints"]},
                    names=[lv.title for lv in levels])
    save_once(registration, manifest)
    reg_hash = sha(registration)
    receipts = {}
    for key, net in models.items():
        dest = folder/key
        dest.mkdir(exist_ok=True)
        for i, lv in enumerate(levels, 1):
            start = dest/f"{i:03}.started.json"
            end = dest/f"{i:03}.json"
            identity = dict(registration=reg_hash, model=key, index=i, name=lv.title)
            if start.exists() or end.exists():
                require(start.exists() and end.exists() and obj(start)["key"] == identity and
                        obj(end)["start"] == sha(start), "Incomplete or inconsistent record, no retry")
            else:
                with start.open("x", encoding="utf-8") as file:
                    json.dump(dict(key=identity, utc=datetime.now(timezone.utc).isoformat()), file)
                result = ride(net,lv)
                save_once(end, dict(start=sha(start),ride=result))
            receipts[f"{key}/{i:03}.json"] = sha(end)
            if i%20 == 0:
                print(key, i, "records stored", flush=True)
    require(len(receipts)==500, "incomplete run")
    save_once(folder/"receipts.json", receipts)
    # Геометрия и сопоставление недоступны политике. Разбор только после последней записи.
    tapes = {k:[] for k in MODEL_IDS}
    for path, checksum in receipts.items():
        require(sha(folder/path)==checksum, "receipt")
        tapes[path.split("/")[0]].append(obj(folder/path)["ride"])
    result = analyse(rows,tapes)
    result.update(split="diverse v2", bank=digest, registration=reg_hash, receipts=sha(folder/"receipts.json"))
    save_once(folder/"errors.json", result)
    dev = obj(OUT/"dev-errors.json")
    summaries = {key:dict(dev=dev["summaries"][key], diverse=result["summaries"][key],
                          delta=result["summaries"][key]["outcomes"].get("SUCCESS",0)-
                                dev["summaries"][key]["outcomes"]["SUCCESS"]) for key in MODEL_IDS}
    save_once(folder/"comparison.json", dict(dev=DEV_DIAGNOSTICS, diverse=sha(folder/"errors.json"), models=summaries,
              common_dev=dev["common_failures"], common_diverse=result["common_failures"]))
    for key in MODEL_IDS:
        print(key, summaries[key]["diverse"]["outcomes"], summaries[key]["delta"])


if __name__ == "__main__":
    require(sys.argv[1:] in ([],["--approved-once"]), "argument")
    spec, models = prepare()
    if sys.argv[1:]:
        evaluate(spec, models)
    else:
        print("Checked frozen models only", list(models), "selection", SEAL)
