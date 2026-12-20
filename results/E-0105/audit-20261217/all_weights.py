"""Побайтовое сопоставление свёрточных параметров каждого опубликованного бюджета и донора."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import io
import json
import zipfile

from evidence import F, OUT, events, publish, read, digest
from optimizer_scope import Shapes

NAMES = [f"layers.{i}.{part}" for part in ("weight","bias") for i in range(3)]


@lru_cache(maxsize=None)
def extract(path):
    body = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        meta, = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        table = Shapes(io.BytesIO(archive.read(meta))).load()["state"]
        assert {k for k in table if k.startswith("layers.")} == set(NAMES)
        data = {}
        for name in NAMES:
            t = table[name]
            buf = archive.read(meta.removesuffix("data.pkl")+"data/"+str(t.key))
            data[name] = t.shape, sha256(buf).hexdigest()
    return sha256(body).hexdigest(), data


def main():
    directory = read(OUT/"optimizer_scope.json")
    slots = {name:tag for tag,names in directory["branches"].items() for name in names}
    runs, sources = [], {}
    for entry in events():
        if isinstance(entry.get("weights"),str):
            sources[entry["weights"]] = F/entry["folder"]/"weights.pt"
        if entry["event"] == "measured":
            runs.append(entry)
    seen = defaultdict(set)
    provenance = {}
    mismatches = []
    missing = defaultdict(list)
    totals = Counter()
    hashlist = sha256()
    for entry in runs:
        folder = F/entry["folder"]
        name = folder.parent.name
        cfg = read(folder/"config.json")
        key = cfg["initial"]
        origin = cfg["config"]["origin"]
        seed = cfg["config"]["seed"]
        path = F/"baselines"/f"{origin}-{seed}"/"weights.pt"
        if not path.is_file() or extract(path)[0] != key:
            path = sources.get(key)
        if path is None or extract(path)[0] != key:
            missing[name].append(folder.name)
            continue
        if name in provenance:
            assert provenance[name] == key
        provenance[name] = key
        initial = extract(path)[1]
        code, last = extract(folder/"weights.pt")
        assert code == entry["weights"]
        changed = tuple(k for k in NAMES if last[k] != initial[k])
        flags = "".join(str(i) for i in range(3) if NAMES[i] in changed) or "-"
        seen[name].add(flags)
        totals[flags] += 1
        hashlist.update(json.dumps([entry["folder"],key,code,changed],separators=(",",":")).encode())
        if ("none" in slots[name] or slots[name].endswith("_nonzero_")) and changed:
            mismatches.append([entry["folder"],slots[name],changed])
    signatures = defaultdict(list)
    for name in sorted(seen):
        signatures[f"{slots[name]} / {'+'.join(sorted(seen[name]))}"].append(name)
    print("measured",len(runs),"missing",len(missing),list(missing)[:4],"mismatch",len(mismatches))
    print("budgets",dict(totals),"branches",{k:len(v) for k,v in signatures.items()})
    assert not missing and len(seen)==2281 and sum(totals.values())==4833
    return dict(scope=digest(OUT/"optimizer_scope.json"), index=hashlist.hexdigest(), budgets=totals,
                conflicts=mismatches, counts={k:len(v) for k,v in signatures.items()}, branches=signatures)


if __name__=="__main__":
    publish("all_weights.json",main(),__file__)
