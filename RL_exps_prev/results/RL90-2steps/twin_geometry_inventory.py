"""Fingerprint every synthetic training wall layout and check its separation from previous banks."""
import argparse
from collections import Counter
import importlib
import json
import sys
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
from hashlib import sha256


def geometry(array):
    values=[]
    for _ in range(4):
        for candidate in (array,array[::-1]):
            values.append(b"\n".join(row.tobytes() for row in candidate))
        array=np.rot90(array,-1)
    return sha256(min(values)).hexdigest()


def main(maps):
    sys.path.insert(0,str(ROOT))
    original=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    all_keys=set();counts=Counter()
    for i in range(maps):
        row=json.loads(rows[i])
        trials=json.loads((SURVEY/"twin-observations"/f"{i:05}.json").read_bytes())
        changes={(v["opened"],v["closed"]) for frame in trials["frames"] for v in frame["variants"]}
        if not changes:continue
        board=np.frombuffer("".join(row["grid"]).encode(),np.uint8).copy()
        board[board!=35]=46
        array=board.reshape(len(row["grid"]),-1)
        assert geometry(array)==row["geometry"]==original.geometry(row["grid"])
        for door,wall in sorted(changes):
            assert board[door]==35 and board[wall]==46
            board[door]=46;board[wall]=35
            key=geometry(array)
            if not counts["layouts"]%250:
                assert key==original.geometry([r.tobytes().decode() for r in array])
            all_keys.add(key);counts["layouts"]+=1
            board[door]=35;board[wall]=46
    excluded=HERE.parent/"diplom-rl90-resource/excluded-before-budget.txt"
    if not excluded.is_file():excluded=HERE/"resource/excluded-before-budget.txt"
    known=set(excluded.read_text(encoding="ascii").splitlines())
    for folder in (*HERE.glob("*-hold"),*HERE.glob("transfer-banks-*")):
        for src in folder.glob("block-*.jsonl"):
            known.update(json.loads(s)["geometry"] for s in src.read_bytes().splitlines())
    overlap=sorted(all_keys&known)
    name=f"twin-geometries-{maps}.txt";put(SURVEY/name,("\n".join(sorted(all_keys))+"\n").encode("ascii"))
    put(SURVEY/f"twin-geometry-audit-{maps}.json",encode(dict(count=counts["layouts"],unique=len(all_keys),
        known=len(known),overlap=overlap,sha256=digest(SURVEY/name))))
    assert not overlap,overlap
    print(maps,len(all_keys),len(known),len(overlap),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("maps",type=int);main(p.parse_args().maps)
