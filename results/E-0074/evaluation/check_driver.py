"""Check D00 primary against the archived driver and resolve actual inference dependencies."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import torch
from check_p01 import Actor, BR, HERE, MOVES, PortNet, observed
from ports import G05
from policy_impl import load_policy

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def main():
    report=json.loads((BR/"D00.json").read_bytes())
    guarded=G05.parent.parent/"guarded"
    observed_files={}
    for name,pin in report["modules"].items():
        source=Path(sys.modules[name].__file__).resolve()
        assert source==guarded/(name+".py")==Path(pin["path"]) and sha(source)==pin["sha256"]
        observed_files[name]=sha(source)
    assert sha(G05)=="a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980"
    archive=G05.with_name("G05-u12-dev.jsonl")
    assert sha(archive)=="ef9d3d3046a3ebc2628180e794311c6ddeb2aa00da92d6ecdb1599418c0b5e44"
    expected={r["name"]:r for r in map(json.loads,archive.read_bytes().splitlines())}
    rows=report["comparisons"]
    assert len(rows)==len({r["name"] for r in rows})==100 and set(expected)=={r["name"] for r in rows}
    for i,r in enumerate(rows):
        ref=expected[r["name"]]
        goal=ref["moves"] if i==0 else ref["moves"][:1]
        assert r["moves"]==r["canonical"]==r["archive"]==goal
        if not i:
            assert r["status"]==ref["status"]
    torch.manual_seed(7401)
    actor=Actor(PortNet(),"H","cycle")
    canonical=load_policy(G05)
    assert type(actor.driver) is type(canonical) and type(canonical).__name__=="GuardedPolicy"
    grid=("F.B.....R","..#.#....",".........","..#.#....",".........")
    obs=observed(grid,(3,2),(2,0))
    from maze.grid import wave
    for field,coord in (("fuel_distance",(0,0)),("repair_distance",(8,0))):
        dist=next(d for pos,d,_ in wave(grid,[coord]) if pos==obs.position)
        obs=replace(obs,**{field:dist})
    for previous,moved in ((None,None),(MOVES[0],True),(MOVES[1],False)):
        view=replace(obs,last_move=previous,moved=moved)
        assert actor.decision(view)[1]==MOVES.index(canonical(view))
    result=dict(source_sha256=sha(BR/"ports.py"),original_source_sha256=sha(BR/"ports-before-driver-fix.py.txt"),
                runtime_sha256=observed_files,G05_sha256=sha(G05),archive_sha256=sha(archive),D00_sha256=sha(BR/"D00.json"),
                direct_synthetic_comparisons=3,starts=len(rows),first_full_length=len(rows[0]["moves"]),differences=0)
    with (HERE/"D00-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))

if __name__=="__main__":
    torch.set_num_threads(1)
    main()
