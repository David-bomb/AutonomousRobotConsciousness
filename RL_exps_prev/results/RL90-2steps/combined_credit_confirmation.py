"""Frozen, resumable W9/combined-credit confirmation; old logs are read-only replay evidence."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import os
import platform
import re
import sys
import tempfile

from prepare_wave3 import HERE, ROOT, SURVEY, encode

FAMILY = "combined-credit"
DIP = ROOT / "results/RL90-2steps"
LOCAL = {
    "": "combined_credit_confirmation.py confirm_terminal.py prepare_wave3.py composition_entry.py combined-credit-plan.json",
    "survey": """combined_credit_policy.py combined-credit-weights.npz combined_action.py grouped_search.py
        first_refuel.py fuel_repair_bridge.py walk_grammar.py walk_grammar.dll walk-turns.bin walk-grammar-rank.npz
        fuel_walk_policy.py fuel_walks.dll fuel_gate.py global_atlas.py composed.py policy.py survey.dll
        directional.py opening_model.py opening.pt goal_model.py goal_data.dll spatial_model.py spatial.dll spatial.pt
        rescue_model.py path_model.py paths.dll paths.bin path-head.pt capacity_worlds.dll""",
    "departure": "departure_v2.py release_phase.py phase.dll lattice.dll survey-v2.dll train-phase-weights.json",
    "fuelreturn": "fuel_policy.py runtime.py fuelreturn.dll survival.py survival.dll witness.dll gate_model.py gate.dll gate.pt weights.json",
    "combined-credit-hold": "manifest.json block-1.jsonl block-2.jsonl",
}
SEALS = ("wave9/seal.json", "origin/inverse-history/seal.json", "capacity-filter/paired-history/freeze.json",
         "belief-rollout/closed-loop-worlds/seal.json")
EXTERNAL = """geodesics/geodesic-fuel/common.py inpainting/conditioned-layouts/common.py
    inpainting/conditioned-layouts/conditioning.py margins/arrival-margin/arrival_policy.py
    margins/arrival-margin/frozen.pt margins/arrival-margin/margin_view.dll origin/arrival-arbitration/banks.py
    origin/arrival-arbitration/sources.py origin/inverse-history/selection.json survey/directional.py
    survey/goal_model.py survey/opening_model.py wave6/final_entry.py wave6/selection.json""".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def immutable(path, value):
    """Publish only complete bytes. A competing writer must have produced identical content."""
    data = encode(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        try:
            if os.name == "nt":
                os.rename(tmp.name, path)  # Windows rename fails if its destination exists.
            else:
                os.link(tmp.name, path)
        except FileExistsError:
            require(path.read_bytes() == data, f"Conflicting frozen file: {path}")
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def snapshot(out):
    require(sys.flags.optimize == 0, "Use ordinary Python; the inherited policies require assertions")
    require(Path(os.environ.get("DIPLOM_ROOT", ROOT)).resolve() == ROOT.resolve(), "Unexpected DIPLOM_ROOT")
    choice = read(out/"selection.json")
    require(choice["family"] == FAMILY, "Wrong selection family")
    cache = {}
    def hashed(path):
        p = path.resolve()
        if p not in cache:
            with p.open("rb") as f:
                h = sha256()
                for part in iter(lambda: f.read(1024*1024), b""):
                    h.update(part)
            cache[p] = h.hexdigest()
        return cache[p]
    for n, h in choice["hashes"].items():
        require(hashed(HERE/n) == h, f"Legacy selection dependency differs: {n}")
    files = {(Path(dr)/n).as_posix(): hashed(HERE/dr/n) for dr, names in LOCAL.items() for n in names.split()}
    parents = {}
    def parent(path, expected=None):
        p = path.resolve()
        h = hashed(p)
        require(expected is None or expected == h, f"Inherited sealed dependency differs: {p}")
        parents[p.relative_to(ROOT).as_posix()] = h
    for n in EXTERNAL:
        parent(DIP/n)
    for n in SEALS:
        p = DIP/n
        parent(p)
        manifest = read(p)
        for file, h in manifest["files"].items():
            parent(p.parent/file, h)
        for file, h in manifest.get("parent_files", {}).items():
            parent(ROOT/file, h)
    banks = read(HERE/"combined-credit-hold/manifest.json")["banks"]
    for n, info in banks.items():
        require(files["combined-credit-hold/"+n] == info["sha256"], f"Changed bank: {n}")
    overrides = set()
    for p in cache:
        if p.suffix == ".py":
            overrides.update(re.findall(r"""(?:environ\.get|getenv)\(\s*["'](RL90_[A-Z0-9_]+)["']""", p.read_text(encoding="utf-8-sig")))
    spec = dict(schema=2, family=FAMILY, selection=hashed(out/"selection.json"), winner=choice["winner"],
                parameters=choice["parameters"], baseline=[0, 0.0], health_period=2, threads=1,
                overrides={name:os.environ.get(name) for name in sorted(overrides)},
                python=platform.python_version(), numpy=version("numpy"), torch=version("torch"),
                local=files, diplom=parents, banks=banks)
    spec["legacy_inputs"] = {}
    if spec["winner"] is not None:
        for row, _ in rows(spec):
            raw = legacy_files(out,row,spec)
            if raw:
                spec["legacy_inputs"][row["name"]] = {str(i):digest_bytes(blob) for i,blob in raw.items()}
    return spec


def registration(out, create=False, require_legacy=False):
    expected = snapshot(out)
    if require_legacy:
        require(expected["legacy_inputs"], "No historical pairs present; register-existing requires the original logs")
    path = out/"verified-v2/registration.json"
    if create:
        immutable(path, expected)
    require(path.is_file() and path.read_bytes() == encode(expected), "Frozen combined-credit registration differs or is missing")
    return expected, digest_bytes(encode(expected))


def rows(spec):
    result = []
    for name, bank in sorted(spec["banks"].items()):
        block = list(map(json.loads, (HERE/"combined-credit-hold"/name).read_bytes().splitlines()))
        require(len(block) == bank["count"] == 100, f"Incomplete bank {name}")
        result.extend((r, name) for r in block)
    require(len(result) == len({r["name"] for r,_ in result}) == len({r["geometry"] for r,_ in result}) == 200,
            "Bank identities overlap")
    return result


_allowed = None
_installed = False


def _audit(event, args):
    if _allowed is None or event not in ("open", "ctypes.dlopen") or not isinstance(args[0], (str, bytes)):
        return
    p = Path(os.fsdecode(args[0])).resolve()
    if p.is_relative_to(ROOT/"venv") or not (p.is_relative_to(ROOT) or p.is_relative_to(HERE)):
        return
    if p.suffix == ".pyc" and p.parent.name == "__pycache__":
        p = p.parent.parent/(p.name.split(".")[0]+".py")
    if p.is_file():
        require(p in _allowed, f"Unregistered runtime dependency: {p}")


@contextmanager
def registered_inputs(spec):
    global _allowed, _installed
    if not _installed:
        sys.addaudithook(_audit)
        _installed = True
    _allowed = ({(HERE/n).resolve() for n in spec["local"]} | {(ROOT/n).resolve() for n in spec["diplom"]})
    try:
        yield
    finally:
        _allowed = None


@lru_cache(maxsize=1)
def runtime():
    sys.path.insert(0, str(SURVEY))
    import combined_credit_policy as policy
    from grouped_search import drive
    from runtime import env_for
    import torch
    torch.set_num_threads(1)
    return env_for, drive, policy


def roles(spec):
    return ((0, spec["baseline"]), (spec["winner"], spec["parameters"]))


def identifier(reg, idx, params):
    return digest_bytes(encode(dict(registration=reg, family=FAMILY, config=idx, parameters=params)))


def context(spec, reg, row, bank):
    return dict(registration=reg, bank=bank, bank_sha256=spec["banks"][bank]["sha256"],
                row_sha256=digest_bytes(encode(row)), id=row["name"], geometry=row["geometry"], health_period=2)


def log_path(out, row):
    return out/"verified-v2/pairs"/(row["name"]+".json")


def check_pair(pair, spec, reg, row, bank):
    ctx = context(spec, reg, row, bank)
    require(pair["context"] == ctx, f"Wrong pair registration or map: {row['name']}")
    runs = pair["runs"]
    require(set(runs) == {str(i) for i,_ in roles(spec)}, "Incomplete paired run")
    for i, params in roles(spec):
        run = runs[str(i)]
        require(run["provenance"] == dict(ctx, policy=identifier(reg,i,params), config=i, parameters=params),
                f"Wrong arm provenance: {row['name']}/{i}")
        r = run["trip"]
        require(run["trip_sha256"] == digest_bytes(encode(r)) and
                (r["id"],r["tier"],r["geometry"],r["config"]) == (row["name"],row["tier"],row["geometry"],i)
                and len(bytes.fromhex(r["actions"])) == r["steps"], f"Invalid trip: {row['name']}/{i}")
    require(pair["runs_sha256"] == digest_bytes(encode(runs)), "Pair checksum mismatch")
    return {i:runs[str(i)]["trip"] for i,_ in roles(spec)}


def compute(args):
    spec, reg, row, bank, legacy = args
    with registered_inputs(spec):
        env_for, drive, policy = runtime()
        params = policy.options()
        require(all(list(params[i]) == p for i,p in roles(spec)), "Frozen menu differs")
        env = env_for(row)
        require(env.health_period == spec["health_period"], "Wrong simulation physics")
        results = drive(env, row, [i for i,_ in roles(spec)], FAMILY, params, policy.scores, None)
    ctx = context(spec, reg, row, bank)
    runs = {}
    for i,param in roles(spec):
        r = results[i]
        if legacy is not None:
            require(json.loads(legacy[i]) == r, f"Frozen replay differs: {row['name']}/{i}")
        runs[str(i)] = dict(trip=r, trip_sha256=digest_bytes(encode(r)),
                            provenance=dict(ctx,policy=identifier(reg,i,param),config=i,parameters=param))
    pair = dict(context=ctx, runs=runs, runs_sha256=digest_bytes(encode(runs)))
    if legacy is not None:
        pair["verified_replay"] = {str(i):digest_bytes(data) for i,data in legacy.items()}
    check_pair(pair,spec,reg,row,bank)
    return pair


def legacy_files(out, row, spec):
    paths = {i:out/f"{row['name']}.{i}.json" for i,_ in roles(spec)}
    if not any(p.exists() for p in paths.values()):
        return None
    require(all(p.is_file() for p in paths.values()), f"Incomplete legacy pair: {row['name']}")
    return {i:p.read_bytes() for i,p in paths.items()}


def preflight(out, spec, reg, pairs, replay=False):
    folder = out/"verified-v2"
    names = {r["name"] for r,_ in pairs}
    require(all(p.stem in names for p in (folder/"pairs").glob("*.json")), "Unregistered paired map")
    expected_files = {f"{n}.{i}.json" for n in names for i,_ in roles(spec)}
    require(all(p.name in expected_files for p in out.glob("*.*.json")), "Unknown legacy map/arm")
    receipt = read(folder/"verified-replay.json") if (folder/"verified-replay.json").exists() else None
    if receipt is not None:
        require(receipt["registration"] == reg and set(receipt["pairs"]) == set(spec["legacy_inputs"]),
                "Replay receipt belongs to a different registration or legacy inventory")
    if not replay and spec["legacy_inputs"]:
        require(receipt is not None, "Legacy replay must be committed before any new episode")
    pending = []
    for row,bank in pairs:
        p = log_path(out,row)
        old = legacy_files(out,row,spec)
        original = {str(i):digest_bytes(blob) for i,blob in old.items()} if old else None
        require(original == spec["legacy_inputs"].get(row["name"]), f"Historical input differs: {row['name']}")
        expected = receipt["pairs"].get(row["name"]) if receipt else None
        if expected:
            require(p.is_file() and digest_bytes(p.read_bytes()) == expected, f"Missing or changed attested pair: {p}")
        if p.exists():
            pair = read(p)
            check_pair(pair,spec,reg,row,bank)
            if old:
                require(pair.get("verified_replay") == {str(i):digest_bytes(v) for i,v in old.items()}, f"Original logs changed: {row['name']}")
            if not replay and (old or "verified_replay" in pair):
                require(expected is not None, f"Legacy replay not committed: {row['name']}")
            if replay and old and expected is None:
                pending.append((spec,reg,row,bank,old))
        elif old and not replay:
            raise ValueError(f"Unverified legacy trips: {row['name']}; run verify-existing first")
        elif old or not replay:
            pending.append((spec,reg,row,bank,old))
    return pending


def run(out, replay=False, workers=1):
    spec, reg = registration(out)
    if spec["winner"] is None:
        return
    bank_rows = rows(spec)
    jobs = preflight(out,spec,reg,bank_rows,replay)
    tracked = ({HERE/n for n in spec["local"]} | {ROOT/n for n in spec["diplom"]} |
               {out/"selection.json",out/"verified-v2/registration.json"})
    def stamps():
        return {p:(s.st_ino,s.st_size,s.st_mtime_ns) for p in tracked for s in (p.stat(),)}
    start = stamps()
    require(registration(out)[1] == reg and start == stamps(), "Inputs changed during validation")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for offset in range(0,len(jobs),8):
            batch=jobs[offset:offset+8]
            complete=list(pool.map(compute,batch))
            require(stamps() == start, "Dependency modified during replay; current batch was not committed")
            for job,pair in zip(batch,complete,strict=True):
                immutable(log_path(out,job[2]),pair)
    require(registration(out)[1] == reg, "Inputs changed while episodes were running")
    if replay:
        attested = {}
        steps = 0
        for row, bank in bank_rows:
            p = log_path(out,row)
            if not p.exists():continue
            pair = read(p)
            if "verified_replay" not in pair:continue
            arms = check_pair(pair,spec,reg,row,bank)
            require(pair["verified_replay"] == {str(i):digest_bytes(v) for i,v in (legacy_files(out,row,spec) or {}).items()},
                    f"Cannot attest absent/changed historical record: {row['name']}")
            attested[row["name"]] = digest_bytes(p.read_bytes())
            steps += sum(r["steps"] for r in arms.values())
        require(attested and set(attested) == set(spec["legacy_inputs"]), "Incomplete historical replay")
        immutable(out/"verified-v2/verified-replay.json",dict(registration=reg,pairs=attested,steps=steps,
                  meaning="Exact frozen replay of previously recorded actions, activation and all terminal fields. Historical dependency versions were not recorded."))
        return
    require(not preflight(out,spec,reg,bank_rows), "Incomplete confirmation")
    blocks={};episodes=[];checksums={}
    for row,bank in bank_rows:
        path=log_path(out,row)
        a,b=(x["outcome"]=="SUCCESS" for x in check_pair(read(path),spec,reg,row,bank).values())
        v=blocks.setdefault(bank,dict(start=spec["banks"][bank]["seed"],baseline=0,candidate=0,rescued=0,lost=0))
        v["baseline"]+=a;v["candidate"]+=b;v["rescued"]+=b and not a;v["lost"]+=a and not b
        episodes.append([row["geometry"],a,b]);checksums[row["name"]]=digest_bytes(path.read_bytes())
    gains=[v["candidate"]-v["baseline"] for v in blocks.values()]
    immutable(out/"decision.json",dict(selection=spec["selection"],registration=reg,blocks=list(blocks.values()),
              qualified=min(gains)>=0 and sum(gains)>=4,episodes=episodes,pairs=checksums))
