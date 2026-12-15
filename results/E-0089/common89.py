import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent
ROOT = R.parent
sys.path[:0] = [str(HERE), str(R / "E-0085"), str(R / "E-0078"),
                str(R / "E-0018"), str(ROOT)]
from common85 import DEV, BANK, E41, env, append, read, save, sha

LABELS = R / "E-0041/runs/Y01L/labels.jsonl"
ROLES = R / "E-0041/runs/Y-SPLIT0/split.json"
RUN = HERE / "runs"
PINS = {
    BANK: "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
    DEV: "c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
    E41: "a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a",
    LABELS: "87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69",
    ROLES: "bc3c8fb42dc37346a44915395a7a49d057f4e78b5144edda08ffc1a3f56a2d5d",
}


def admitted(path):
    if path not in PINS or sha(path) != PINS[path]:
        raise ValueError(f"unapproved or changed data: {path}")
    return path


def output(tag):
    path = RUN / tag
    path.mkdir(parents=True, exist_ok=False)
    inherited = [R / "E-0085" / n for n in ("common85.py", "routes85.py")]
    inherited += [R / "E-0078" / n for n in ("mass_policy.py", "guard_base.py", "route_base.py",
                                               "direction_base.py", "service_expert.py")]
    inherited += [R / "E-0018/policy.py", *[ROOT / "maze" / (n+".py") for n in
                  ("environment", "levels", "grid", "interface", "memory")]]
    files = [*HERE.glob("*.py"), HERE/"protocol.md", *inherited]
    save(path / "pins.json", dict(code={str(p.relative_to(ROOT)): sha(p) for p in files},
                                  data={str(p.relative_to(ROOT)): v for p,v in PINS.items()}))
    return path


def split():
    p = RUN / "LR-LOCK/split.json"
    if sha(p) != json.loads((p.parent/"result.json").read_bytes())["split"]:
        raise ValueError("map assignment changed")
    return json.loads(p.read_bytes())


def lock(out):
    from collections import Counter
    import numpy as np

    def canonical(grid):
        road = np.asarray([list(s) for s in grid]) != "#"
        y,x = np.where(road)
        road = road[y.min():y.max()+1, x.min():x.max()+1]
        forms = []
        for k in range(4):
            turned = np.rot90(road,k)
            for a in (turned, np.fliplr(turned)):
                forms.append(str(a.shape).encode()+b"/"+a.tobytes())
        return hashlib.sha256(min(forms)).hexdigest()

    for path in PINS:
        admitted(path)
    maps,dev = read(BANK),read(DEV)
    registered = json.loads(ROLES.read_bytes())
    roles = {k:set(registered[k]) for k in ("fit","tune","held")}
    groups = {k:{} for k in ("fit","rl","tune","held")}
    for f in sorted({m["family"] for m in maps}):
        ids = sorted((i for i,m in enumerate(maps) if m["family"]==f),
                     key=lambda i: hashlib.sha256(("89001/"+maps[i]["name"]).encode()).digest())
        for k,start,count in (("fit",0,96),("rl",96,80),("tune",0,10),("held",0,20)):
            eligible = roles["fit" if k=="rl" else k]
            groups[k][f] = [i for i in ids if maps[i]["name"] in eligible][start:start+count]
            assert len(groups[k][f]) == count
    checked = [(k,maps[i]) for k,families in groups.items() for ids in families.values() for i in ids]
    checked.extend(("dev",m) for m in dev)
    fingerprints = [dict(role=k,name=m["name"],geometry=canonical(m["grid"])) for k,m in checked]
    assert len({r["geometry"] for r in fingerprints}) == len(fingerprints)
    save(out/"fingerprints.json",fingerprints)
    save(out/"split.json",groups)
    save(out/"result.json",dict(split=sha(out/"split.json"), fingerprints=sha(out/"fingerprints.json"),
                               overlaps=0, sizes=Counter(r["role"] for r in fingerprints)))


if __name__ == "__main__":
    lock(output("LR-LOCK"))
