"""AM-PHASE-v. Independent degree-based interventions on the fixed 10 T01 pilot geometries."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[1]
sys.path[:0]=[str(EXP),str(EXP/"verifier"),str(ROOT/"results/E-0018"),str(ROOT)]
from audit_teacher import distances,legal
from mass_policy import Encoder,Model
from policy import BlindView,MOVES
from maze.environment import Environment,Status
from maze.levels import Level

RUN=EXP/"runs"
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
WEIGHTS=ROOT/"results/E-0041/runs/Y05/frozen.pt"
MODES=("none","junction-only","corridor-only","all")
ANCHORS={"p":"28c1f32e249f468196b37c552aa9973e19e13937c701b5b1213428445c423109",
         "t":"e763c4e08cfee98e932fb337f32e8449ba24aa0ea7acbb45f6f0ce6c8c095ea6"}


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(p,obj):
    with p.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)


def append(p,obj):
    with p.open("a",encoding="utf-8") as f:
        f.write(json.dumps(obj,ensure_ascii=False)+"\n")


def bind():
    assert sha(BANK)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert sha(WEIGHTS)=="a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a"
    split=RUN/"AM-LOCK/split.json"
    assert sha(split)==read(split.parent/"result.json")["sha"]
    parents={s:RUN/f"AM-FACT-{s}/episodes.jsonl" for s in ANCHORS}
    assert {s:sha(p) for s,p in parents.items()}==ANCHORS
    sources=[EXP/f for f in ("mass_policy.py","service_expert.py","guard_base.py","direction_base.py","route_base.py")]
    inputs=read(RUN/"AM-PHASE-p/inputs.json")
    assert all(sha(p)==inputs["code"][p.name] for p in sources)
    assert read(RUN/"AM-PHASE-p/result.json")["maps"]==10
    files=[BANK,WEIGHTS,split,*parents.values(),RUN/"AM-PHASE-p/episodes.jsonl",*sources,
           Path(__file__),EXP/"verifier/audit_teacher.py",ROOT/"results/E-0018/policy.py",
           *(ROOT/"maze"/f for f in ("environment.py","grid.py","interface.py","memory.py","levels.py"))]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def degree(window):
    w=window
    north,east,south,west=(w[0][1]!="#",w[1][2]!="#",w[2][1]!="#",w[1][0]!="#")
    return sum([north,east,south,west,north and east and w[0][2]!="#",south and east and w[2][2]!="#",
                south and west and w[2][0]!="#",north and west and w[0][0]!="#"])


def group_action(rank,cmd):
    weights=torch.from_numpy(rank).softmax(0).numpy()
    mass=np.zeros(8,np.float32)
    np.add.at(mass,np.asarray(cmd),weights)
    return int(mass.argmax())


def use_oracle(mode,k):
    return mode=="all" or (mode=="junction-only" and k>=3) or (mode=="corridor-only" and k<=2)


def run():
    out=HERE/"AM-PHASE-v"
    frozen=read(out/"freeze.json")
    assert frozen==bind()
    bank=rows(BANK)
    selected=[bank[block[0]] for block in read(RUN/"AM-LOCK/split.json")["held"]]
    author={(r["name"],r["mode"]):r for r in rows(RUN/"AM-PHASE-p/episodes.jsonl")}
    anchors={(r["name"],r["mode"]):r for r in rows(RUN/"AM-FACT-p/episodes.jsonl")}
    assert len(author)==len(anchors)==40
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    net=Model().eval()
    net.source.load_state_dict(torch.load(WEIGHTS,weights_only=True,map_location="cpu"))
    write(out/"started.json",dict(utc=datetime.now(timezone.utc).isoformat(),torch=torch.__version__,threads=1))
    records=[]
    for r in selected:
        grid=tuple(line.replace("A",".") for line in r["grid"])
        w=len(grid[0])
        field={}
        for mode in MODES:
            append(out/"calls.jsonl",dict(name=r["name"],mode=mode,utc=datetime.now(timezone.utc).isoformat()))
            scene=Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])))
            encoder=Encoder(net.source)
            moves,public,oracle,degrees=[],[],[],[]
            while scene.status is Status.RUNNING:
                view=BlindView.observe(scene.view)
                _,rank,proposals,_,sites=encoder.encode(view)
                k=degree(view.window)
                options=list(legal(grid,view.position))
                assert k==len(options)
                true_moves=[]
                for site in sites:
                    target=int(site)%w,int(site)//w
                    if target not in field:
                        field[target]=distances(grid,target)
                    exact=field[target]
                    true_moves.append(min(a for a,n in options if exact[n]==exact[view.position]-1))
                p=group_action(rank,proposals)
                o=group_action(rank,true_moves)
                a=o if use_oracle(mode,k) else p
                scene.step(MOVES[a])
                assert scene.moved
                moves.append(str(a)); public.append(str(p)); oracle.append(str(o)); degrees.append(str(k))
            row=dict(name=r["name"],family=r["family"],mode=mode,moves="".join(moves),public="".join(public),
                     oracle="".join(oracle),degree="".join(degrees),steps=scene.steps,refuels=scene.refuels,
                     repairs=scene.repairs,status=scene.status.name,success=int(scene.status is Status.SUCCESS))
            append(out/"episodes.jsonl",row)
            ref=author[r["name"],mode]
            assert all(ref[key]==val for key,val in row.items())
            if mode in ("none","all"):
                prev=anchors[r["name"],"PP" if mode=="none" else "PO"]
                assert all(row[k]==prev[k] for k in ("moves","steps","status","success","refuels","repairs"))
            records.append(row)
    assert frozen==bind()
    write(out/"pilot.json",dict(maps=10,rides=len(records),commands=sum(r["steps"] for r in records),
           exact=True,wins={m:sum(r["success"] for r in records if r["mode"]==m) for m in MODES},
           phase_tape_sha=sha(out/"episodes.jsonl")))


if __name__=="__main__":
    if sys.argv[1:]==["freeze"]:
        frozen=bind()
        out=HERE/"AM-PHASE-v"
        out.mkdir(exist_ok=False)
        write(out/"freeze.json",frozen)
    elif sys.argv[1:]==["run"]:
        run()
    else:
        raise SystemExit("use freeze or run")
