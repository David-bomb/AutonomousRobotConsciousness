"""Независимая сверка геометрии и итоговой квитанции по сохранённым байтам T01."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from prepare_t01 import HERE, PRIVATE, digest


def canonical(grid):
    wall = ord("#")
    roads = [(x,y) for y,row in enumerate(grid) for x,ch in enumerate(row) if ch != "#"]
    forms = []
    for turn in range(4):
        xs,ys=zip(*roads)
        lo_x,hi_x,lo_y,hi_y = min(xs),max(xs),min(ys),max(ys)
        board=[bytearray([wall])*(hi_x-lo_x+3) for _ in range(hi_y-lo_y+3)]
        for x,y in roads:
            board[y-lo_y+1][x-lo_x+1]=ord(".")
        forms.extend((b"\n".join(board),b"\n".join(row[::-1] for row in board)))
        roads=[(-y,x) for x,y in roads]
    return sha256(min(forms)).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]


def save(name,data):
    with (HERE/name).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")


def admission():
    gate_path=HERE/"geometry-audit.json"
    gate=json.loads(gate_path.read_bytes())
    for name,h in gate["sha256"].items():
        assert digest(HERE/name)==h,name
    src=PRIVATE/"candidate.jsonl"
    maps=rows(src)
    keys={canonical(m["grid"]) for m in maps}
    assert len(keys)==len(maps)==8000 and keys==set((HERE/"train-fingerprints.txt").read_text("ascii").split())
    assert keys.isdisjoint((PRIVATE/"checked-archive-fingerprints.txt").read_text("ascii").split())
    assert all(n==0 for n in gate["overlaps"].values()) and gate["controls"]["equivalent_variants"]==384
    assert not (PRIVATE/"witness-started.json").exists()
    save("admission-check.json",dict(maps=len(maps),independent_fingerprint_matches=len(keys),
         archive_overlaps=0,all_registered_reference_overlaps=0,train_sha256=digest(src),
         gate_sha256=digest(gate_path),verification_code_sha256=digest(Path(__file__))))


def finish():
    manifest_path=HERE/"manifest.json"
    manifest=json.loads(manifest_path.read_bytes())
    for name,h in manifest["artifacts_sha256"].items():
        assert digest(HERE/name)==h,name
    admitted=json.loads((HERE/"admission-check.json").read_bytes())
    assert admitted["verification_code_sha256"]==digest(Path(__file__))
    assert admitted["gate_sha256"]==manifest["geometry_audit_sha256"]
    assert admitted["train_sha256"]==manifest["sha256"]
    maps=rows(HERE/"train.jsonl")
    outcomes=rows(PRIVATE/"witnesses.jsonl")
    certs=rows(PRIVATE/"routes.jsonl")
    assert len(maps)==len(outcomes)==len(certs)==manifest["witness_success"]==8000
    for m,out,cert in zip(maps,outcomes,certs):
        assert m["name"]==out["name"]==cert["name"]
        assert out["status"]=="SUCCESS" and out["steps"]==len(cert["path"])-1
        x,y=cert["path"][0]
        assert m["grid"][y][x]=="A"
        x,y=cert["path"][-1]
        assert m["grid"][y][x]=="B"
    reasons=Counter(r["reason"] for r in rows(PRIVATE/"rejections.jsonl"))
    assert reasons==json.loads((HERE/"geometry-audit.json").read_bytes())["retries_by_reason"]
    steps=sum(r["steps"] for r in outcomes)
    assert steps==manifest["witness_steps"]
    save("release-check.json",dict(verified_train_sha256=digest(HERE/"train.jsonl"),verified_maps=len(maps),
         matching_native_witnesses=len(outcomes),physical_commands=steps,manifest_sha256=digest(manifest_path),
         admission_check_sha256=digest(HERE/"admission-check.json"),native_witness_log_sha256=digest(PRIVATE/"witnesses.jsonl")))


if __name__=="__main__":
    {"admission":admission,"finish":finish}[sys.argv[1]]()
