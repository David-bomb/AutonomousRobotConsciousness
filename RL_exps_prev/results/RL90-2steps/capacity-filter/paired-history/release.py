"""Build a checksummed release from local outputs and the frozen implementation."""
from importlib.metadata import version
from pathlib import Path
import platform, shutil, sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from pair_common import HERE, LAB, DIP, RUN, EXTERNAL, sha, read, write

FILES = """pair_common.py paired.py physical.py causal.py proposal_audit.py banks.py
seal.py audit.py ledger.py verify_api.py compare.py report.py release.py unpack.py
submission.py publish.ps1 plan.md freeze.json registration.json proposal-audit.json
banks.json excluded.txt hold-1.jsonl hold-2.jsonl causal.jsonl hold-1-result.json
hold-2-result.json causal-result.json comparison.json audit.json api-audit.json
changed-trips.json""".split()
DIRS = """proposal-records trips-hold-1 trips-hold-2 observations-hold-1
observations-hold-2 observations-causal causal-trips api-hold-1 api-hold-2""".split()

def archive(path, members):
    with ZipFile(path, "w") as z:
        for name, source in sorted(members.items()):
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            z.writestr(info, source.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(path) as z:
        assert z.testzip() is None

def components():
    result = {}
    external = {}
    def add(root, name, path, expected=None):
        p = path.resolve()
        relative = p.relative_to(root.resolve()).as_posix()
        if expected: assert sha(p) == expected, (relative, expected, sha(p))
        key = name + "/" + relative
        if p.name == "paths.bin" or p.name == "complete.zip":
            external[key] = sha(p)
        else:
            result[key] = p
    for name, digest in read(HERE/"freeze.json")["parent_files"].items():
        add(DIP, "diplom", DIP/name, digest)
    for name, digest in read(RUN/"wave9/seal.json")["files"].items():
        add(DIP, "diplom", RUN/"wave9"/name, digest)
    for folder, names in {
        "policy-history/replay-origins": "external-effects.json",
        "inpainting/conditioned-layouts": "common.py conditioning.py worlds.py conditioned.dll conditioned.cpp layout-weights.bin density.bin family.npz",
        "geodesics/geodesic-fuel": "common.py",
        "survey": "capacity_worlds.cpp station_capacity.h mixed_worlds.cpp origin_witness.cpp",
    }.items():
        for name in names.split():
            p = RUN/folder/name
            if p.is_file(): add(DIP, "diplom", p)
    add(LAB, "lab", LAB/"projects/diplom-rl90/capacity_causal_data.py", read(HERE/"freeze.json")["original_sampling"])
    import importlib
    builder=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    add(DIP,"diplom",Path(builder.__file__),read(HERE/"banks.json")["generator"])
    # Additional Python adapters imported by one real, applicable public decision.
    from pair_common import restore, q9
    from paired import assess
    sample = read(next((HERE/"observations-hold-1").glob("*.json")))
    v = restore(sample["view"]); old = tuple(sample["previous"])
    assert assess(v, old, int(q9(v,old).argmax()))["alternative"] == sample["alternative"]
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name: continue
        p = Path(name).resolve()
        if p.suffix != ".py": continue
        if p.is_relative_to(RUN) or p.is_relative_to(DIP/"maze") or p.is_relative_to(DIP/"results/E-0016"):
            add(DIP, "diplom", p)
    return result, external

def main():
    from report import render
    from seal import verify
    verify()
    dest = HERE/"release"; dest.mkdir(exist_ok=True)
    for f in FILES: shutil.copy2(HERE/f, dest/f)
    raw = {p.relative_to(HERE).as_posix():p for d in DIRS for p in (HERE/d).glob("*.json")}
    assert len([k for k in raw if k.startswith("proposal-records/")])==912
    assert all(len(list((HERE/d).glob("*.json")))==100 for d in ("trips-hold-1","trips-hold-2","causal-trips","api-hold-1","api-hold-2"))
    archive(dest/"raw.zip", raw)
    archive(dest/"inputs.zip", {"inputs/ordinary-labelled-train.json":EXTERNAL})
    parts, external = components(); archive(dest/"components.zip", parts)
    write(dest/"components.json", dict(files={k:sha(v) for k,v in sorted(parts.items())},external=external))
    write(dest/"environment.json", dict(python=sys.version, host=platform.platform(),
          installed={k:version(k) for k in ("torch","numpy")},native="Windows x64", period=2))
    (dest/"README.md").write_text(render(),encoding="utf-8")
    names=[p for p in dest.iterdir() if p.is_file() and p.name not in ("complete.zip","manifest.json")]
    write(dest/"manifest.json", dict(files={p.name:sha(p) for p in sorted(names)},raw_records=len(raw),
           component_files=len(parts),external=external))
    archive(dest/"complete.zip", {p.name:p for p in names+[dest/"manifest.json"]})
    print("release",len(names)+2,"sha256",sha(dest/"complete.zip"),flush=True)
if __name__=="__main__":main()
