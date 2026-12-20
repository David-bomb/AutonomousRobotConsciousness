"""Verify the independently retrained prefixes after an interruption on 16 December."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

from cuda_profile import HERE, guard


def digest(data):
    return sha256(data).hexdigest()


def check(folder):
    new = HERE/folder
    saved = HERE/"recovery-220405"/folder
    old_waves = (saved/"waves.jsonl").read_bytes()
    valid = old_waves.rstrip(b"\x00")
    assert valid.endswith(b"\n")
    rows = [json.loads(x) for x in valid.splitlines()]
    assert (new/"waves.jsonl").read_bytes().startswith(valid)
    old_tape = (saved/"train.jsonl").read_bytes()
    prefix = old_tape.rstrip(b"\x00")
    assert prefix.endswith(b"\n")
    assert (new/"train.jsonl").read_bytes().startswith(prefix)
    assert all((new/f).read_bytes()==(saved/f).read_bytes()
               for f in ("initial.json","plan.json","short-maps.json"))
    for name in ("weights.pt","stage/rides.json","stage/result.json"):
        if (saved/name).is_file():
            assert (new/name).read_bytes()==(saved/name).read_bytes()
    last = rows[-1]
    result = dict(confirmed_waves=len(rows), wave_prefix=digest(valid), last_wave=last,
                  episodes_on_disk=len(prefix.splitlines()), episodes_on_last_wave=last["groups"]*4,
                  tape_prefix=digest(prefix), zero_tail_tape=len(old_tape)-len(prefix),
                  zero_tail_waves=len(old_waves)-len(valid),
                  archived_files={p.relative_to(saved).as_posix():digest(p.read_bytes())
                                  for p in sorted(saved.rglob("*")) if p.is_file()})
    if folder == "A/scratch/b06":
        assert not any((saved/"stage/plan.json").read_bytes())
        assert gzip.decompress((saved/"state.pt.gz").read_bytes())[:2]==b"PK"
        assert last["tape"]==digest(prefix)
    else:
        snapshot = (saved/"state.pt.gz").read_bytes()
        assert len(snapshot.rstrip(b"\x00"))==22
    return result


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Check requires assertions")
    sys.addaudithook(guard)
    checked = {p:check(p) for p in ("A/scratch/b06","A/scratch/b07","B/scratch/b06")}
    path = HERE/"recovery-verified.json"
    if path.exists():
        assert json.loads(path.read_bytes())==checked
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(checked,f,indent=2)
    print({k:v["confirmed_waves"] for k,v in checked.items()})
