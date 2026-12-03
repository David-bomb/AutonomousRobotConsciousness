"""Train the additional protected-policy parameters on period-two physical trajectories."""
import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DIPLOM = STUDY.parents[1]
ARCHIVE = DIPLOM / "results/diplom-rl80"
E16 = DIPLOM / "results/E-0016"
sys.path[:0] = [str(DIPLOM), str(ARCHIVE)]
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from maze.environment import Environment, Status
from maze.grid import destination
from maze.interface import Move
from tree_policy import TreeEvidence, TreeNet
from protected_policy import Protected
from geodesic_probe import Evidence

data = import_module("results.E-0016.data")
prev = import_module("results.E-0016.prev-two.adapter")
MOVES = tuple(Move)
EARLY = STUDY / "conservative/early.pt"
LATE = STUDY / "shared/late.pt"
CORRECTOR = STUDY / "conservative/model.pt"
SENSOR_BANK = E16 / "sequence/train.jsonl"
TREE_BANK = ARCHIVE / "handover-search/train.jsonl"
MORPH_BANK = ARCHIVE / "panel-search/holdout.jsonl"

def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()

def json_write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_bytes()) != obj:
            raise ValueError(f"Different existing record at {path}")
        return
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)

def load_pt(path):
    return torch.load(path, weights_only=True, map_location="cpu")

def save_pt(path, pack):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    tmp = path.with_suffix(".pending")
    torch.save(pack, tmp)
    tmp.replace(path)

def get_sets():
    trajectories = data.rows(SENSOR_BANK)
    tree = data.read(ARCHIVE / "tree-search/protocol.json")
    morph = data.read(ARCHIVE / "protected-search/learned/protocol.json")
    result = {
        "sensor-demo": trajectories[:200],
        "sensor-own": trajectories[500:600],
        "sensor-check": trajectories[1500:1600],
    }
    for name, params, bank in (("tree", tree, TREE_BANK), ("morph", morph, MORPH_BANK)):
        lookup = {r["name"]:r for r in data.rows(bank)}
        for stage in ("fit", "select"):
            result[f"{name}-{stage}"] = [lookup[n] for n in params[stage]]
    expected_sizes = [200,100,100,60,88,64,100]
    assert [len(r) for r in result.values()] == expected_sizes
    all_hashes = [r["geometry"] for rows in result.values() for r in rows]
    assert len(set(all_hashes)) == len(all_hashes)
    options = {"tree":tree["settings"], "morph":morph["settings"]}
    assert np.shape(options["tree"]) == (12,7) and np.shape(options["morph"]) == (15,12)
    return result, options

def register():
    sets, options = get_sets()
    inputs = [SENSOR_BANK, TREE_BANK, MORPH_BANK,
              ARCHIVE / "tree-search/protocol.json", ARCHIVE / "protected-search/learned/protocol.json",
              ARCHIVE / "tree_policy.py", ARCHIVE / "tree_paths.dll", ARCHIVE / "geodesic_evidence.dll",
              ARCHIVE / "protected_policy.py", ARCHIVE / "morphology_worlds.dll"]
    json_write(HERE / "registration.json", {
        "maps":{tag:[r["name"] for r in rows] for tag,rows in sets.items()},
        "options":options, "input_sha256":{str(p.relative_to(DIPLOM)):digest(p) for p in inputs},
        "physics":{"health_period":2,"first_loss_at":2,"repair_resets_phase":False},
        "sensor":"200 new-physics oracle routes, 100 own routes; first 50 steps before both services; 100 held-out train maps. Same conditional distance-direction labels, uniform per geometry; zero start, 360 Adam iterations.",
        "terminal":"Original balanced train subsets, 12 then 15 candidate vectors. Rank by actual terminal SUCCESS. Best four nonzero, their mean, and zero compete on each separate select set; first on ties.",
        "parents":"New-physics early, late, and conservative correction. No archived learned parameter may enter the evaluated pack.",
        "architecture":"Unchanged archived protected_policy.load including fixed switch thresholds, unscaled hardware readings, and geometry feature code.",
        "test_data":"No control, dev or confirmation trajectories or scores enter any of these stages."})
    return sets, options

def init_worker(stage, pack=None):
    global NET, TREE, GEODESIC, TEACHER
    torch.set_num_threads(1)
    if stage.startswith("sensor-"):
        NET = prev.PrevNet("plain").eval().requires_grad_(False)
        NET.load_state_dict(load_pt(EARLY))
        TREE, GEODESIC = TreeEvidence(), Evidence()
        TEACHER = import_module("results.RL-2steps.shared.teacher").Teacher
    elif stage.startswith("tree-"):
        NET = TreeNet(pack)
    else:
        NET = Protected(pack)

def geometry_sample(row, env, past, tree, geodesic):
    v=env.view
    legal=np.asarray([destination(v.window,(1,1),move) is not None for move in MOVES])
    if legal.sum()<=1:return None
    ds=v.fuel_distance,v.repair_distance
    stocks=v.fuel,v.health
    active=[i for i in (0,1) if ds[i]>0]
    if not active:return None
    urgent=min(active,key=lambda i:stocks[i]-ds[i])
    if stocks[urgent]-ds[urgent]>12:return None
    z=tree.features(v,past)[:,urgent]
    if not z[:,1].any():return None
    allowed=legal & (geodesic.features(v,past)[:,urgent,1]>0)
    truth=env._lengths["FR"[urgent]]
    target=np.zeros(8,bool)
    for i,move in enumerate(MOVES):
        if legal[i]:
            target[i]=truth[destination(env.level.grid,v.position,move)]<ds[urgent]
    assert target.any() and not np.any(target & ~allowed)
    if row["family"] in ("corridors","branching") and ds[urgent]<=55:
        assert not np.any(target & (z[:,1]<=0))
    return z,target,allowed,legal,urgent


@torch.inference_mode()
def sensor_row(args):
    row, stage, stamp, index = args
    folder = HERE / "records" / stage
    output = folder / (row["name"] + ".npz")
    if output.exists():
        with np.load(output) as z:
            assert str(z["stamp"]) == stamp
        return
    level = data.level(row)
    env = Environment(level, health_period=2)
    script = None
    cached = None
    if stage=="sensor-demo":
        from demos import for_map
        archived=HERE/"geometry"/(row["name"]+".npz")
        if archived.exists():
            with np.load(archived) as z:
                receipt=STUDY/"shared/cache"/f"clean-{(index//10)*10:04d}.json"
                assert str(z["geometry"])==row["geometry"] and str(z["source"])==digest(receipt)
                script=z["script"].tolist()
                ref=data.read(receipt)[index%10]
                assert ref["map"]==row["name"] and script==list(map(int,ref["actions"]))
                cached=dict(zip(z["steps"].tolist(),zip(z["x"],z["y"],z["mask"],z["legal"],z["urgent"]),strict=True))
        else:
            expert=TEACHER(level)
            script=for_map(row,index,expert)
            expert.remaining.cache_clear()
    past = (None, None)
    commands = bytearray()
    features, labels, masks = [], [], []
    while env.status==Status.RUNNING and env.steps<50 and not (env.refuels and env.repairs):
        v = env.view
        if script is not None and env.steps>=len(script):break
        sample=geometry_sample(row,env,past,TREE,GEODESIC) if cached is None else cached.get(env.steps)
        if script is None or sample is not None:
            pack=NET.features(v,past)
            q,signs,_=NET.heads(*prev.tensor_batch([pack]))
            scores=q[0].numpy()
        action=int(scores.argmax()) if script is None else script[env.steps]
        if sample is not None:
            z,target,allowed,legal,urgent=sample
            assert np.array_equal(legal,pack[-1])
            idx=1-urgent if v.health<v.fuel else urgent
            probability=signs[0,:,idx,:].softmax(-1)[:,0].numpy()
            norm=(scores-scores[legal].max())/max(.5,float(scores[legal].std()))
            features.append(np.column_stack((z,probability,np.clip(norm,-3,0))))
            labels.append(target)
            masks.append(allowed)
        past = v.fuel_distance,v.repair_distance
        commands.append(action)
        env.step(MOVES[action])
    tmp = output.with_suffix(".pending")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, x=np.asarray(features,np.float32).reshape(-1,8,8),
                             y=np.asarray(labels,bool).reshape(-1,8), mask=np.asarray(masks,bool).reshape(-1,8),
                             stamp=stamp, steps=env.steps, outcome=env.status.name, actions_sha256=sha256(commands).hexdigest())
    tmp.replace(output)

def run_workers(function, stage, jobs, workers, pack=None):
    (HERE / "records" / stage).mkdir(parents=True, exist_ok=True)
    if workers==1:
        init_worker(stage, pack)
        for i,job in enumerate(jobs,1):
            function(job)
            if i%25==0: print(stage,i,flush=True)
    else:
        with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(stage,pack)) as executor:
            for i,_ in enumerate(executor.map(function,jobs,chunksize=1),1):
                if i%25==0: print(stage,i,flush=True)

def sensor(stage, rows, workers):
    inputs = [EARLY, STUDY/"shared/teacher.py", DIPLOM/"maze/environment.py", HERE/"registration.json", Path(__file__)]
    if stage=="sensor-demo":
        from demos import register as register_demos
        register_demos()
        inputs.extend([HERE/"demo-protocol.json",HERE/"demos.py"])
    stamp = {str(p.relative_to(DIPLOM)):digest(p) for p in inputs}
    manifest = HERE / (stage+"-inputs.json")
    json_write(manifest, stamp)
    signature = digest(manifest)
    run_workers(sensor_row,stage,[(r,stage,signature,index) for index,r in enumerate(rows)],workers)

def arrays(stages, sets):
    xs,ys,masks,weights = [],[],[],[]
    for stage in stages:
        for row in sets[stage]:
            path = HERE/"records"/stage/(row["name"]+".npz")
            with np.load(path) as z:
                n = len(z["x"])
                if not n:continue
                xs.append(z["x"])
                ys.append(z["y"])
                masks.append(z["mask"])
                weights.append(np.full(n,1.0/n,np.float32))
    return tuple(torch.from_numpy(np.concatenate(col)) for col in (xs,ys,masks,weights))

def fit_sensor(sets):
    torch.set_num_threads(1)
    x,y,legal,weight = arrays(("sensor-demo","sensor-own"),sets)
    coeff = torch.zeros(8, requires_grad=True)
    optimizer = torch.optim.Adam([coeff], lr=.06)
    for i in range(360):
        logits = (x@coeff).masked_fill(~legal,-1000.)
        loss = (-(logits.log_softmax(1)*y).sum(1)/y.sum(1)*weight).sum()/weight.sum()+.001*coeff.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        hx,hy,hm,_ = arrays(("sensor-check",),sets)
        chosen = (hx@coeff).masked_fill(~hm,-1000.).argmax(1)
        right = int(hy[np.arange(len(hx)),chosen].sum())
        json_write(HERE/"sensor.json", dict(rows=len(x),held=len(hx),correct=right,
            loss=float(loss.detach()),weights=coeff.detach().tolist()))

def package(which):
    if which=="tree":
        return dict(format="tree-length-window-1", early=load_pt(EARLY), late=load_pt(LATE),
                    thresholds=torch.tensor([9,9,-101]),sensor=torch.tensor(data.read(HERE/"sensor.json")["weights"],dtype=torch.float64),
                    residual=torch.zeros(7,dtype=torch.float64))
    tree = load_pt(HERE/"tree.pt")
    parent = load_pt(CORRECTOR)
    for key in ("early","late"):
        def equal(a,b):
            if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
            return torch.equal(a,b) if torch.is_tensor(a) else a==b
        if not equal(tree[key],parent[key]):raise ValueError("Component mismatch: "+key)
    tree.update(format="protected-tree-morph-1",samples=384,
                cautious_dim=parent["dim"],cautious_state=parent["correction"],cautious_threshold=float(parent["threshold"]),
                morph=torch.zeros(12,dtype=torch.float64))
    return tree

@torch.inference_mode()
def terminal_row(args):
    row, stage, options, stamp = args
    path = HERE/"records"/stage/(row["name"]+".json")
    if path.exists():
        assert data.read(path)["stamp"]==stamp
        return
    env = Environment(data.level(row),health_period=2)
    choices, late_choices = {}, {}
    outs = [None]*len(options)

    def finish(group, env, past, seen, actions):
        # Every option in a group has produced exactly these physical actions.
        # Split only at its first different decision. The full simulator state
        # is deep-copied at that point so both child paths can continue normally.
        while env.status==Status.RUNNING:
            v = env.view
            key = v,past
            exact = key,env.steps%2
            if exact in seen:break
            seen.add(exact)
            if NET.route(v,NET.cfg):
                if v not in late_choices:late_choices[v]=int(NET.late_scores(v).argmax())
                decisions={late_choices[v]:group}
            else:
                if key not in choices:
                    base,fields = NET.early_parts(v,past)
                    choices[key] = (base[None,:]+options@fields.T).argmax(1)
                decisions={}
                for i in group:
                    a=int(choices[key][i])
                    decisions.setdefault(a,[]).append(i)
            past = v.fuel_distance,v.repair_distance
            if len(decisions)>1:
                for a,idx in decisions.items():
                    branch=deepcopy(env)
                    branch.step(MOVES[a])
                    finish(idx,branch,past,seen.copy(),actions+bytes([a]))
                return
            a=next(iter(decisions))
            actions.append(a)
            env.step(MOVES[a])
        result = dict(outcome=env.status.name if env.status!=Status.RUNNING else "EXACT_CYCLE",
                      steps=env.steps,repairs=env.repairs,refuels=env.refuels,actions_sha256=sha256(actions).hexdigest())
        for i in group:outs[i]=result

    finish(list(range(len(options))),env,(None,None),set(),bytearray())
    assert all(r is not None for r in outs)
    json_write(path, dict(map=row["name"],geometry=row["geometry"],tier=row["tier"],stamp=stamp,trials=outs))

def terminal(stage, rows, options, workers):
    which, purpose = stage.split("-")
    if purpose=="select":
        scores = np.array(data.read(HERE/(which+"-fit.json"))["wins"])
        leaders = options[np.argsort(-scores[1:],kind="stable")[:4]+1]
        options = np.vstack((options[0],leaders,leaders.mean(0)))
    pack = package(which)
    files = [HERE/"registration.json", HERE/"sensor.json", EARLY, LATE, Path(__file__), DIPLOM/"maze/environment.py"]
    if which=="morph":files.extend([HERE/"tree.pt",CORRECTOR])
    manifest = HERE/(stage+"-inputs.json")
    json_write(manifest,dict(sources={str(p.relative_to(DIPLOM)):digest(p) for p in files},options=options.tolist()))
    signature = digest(manifest)
    run_workers(terminal_row,stage,[(r,stage,options,signature) for r in rows],workers,pack)
    scores = np.zeros(len(options),int)
    for r in rows:
        record = data.read(HERE/"records"/stage/(r["name"]+".json"))
        assert record["stamp"]==signature
        scores+=np.asarray([row["outcome"]=="SUCCESS" for row in record["trials"]])
    json_write(HERE/(stage+".json"),dict(options=options.tolist(),wins=scores.tolist(),stamp=signature,maps=len(rows)))
    if purpose=="select":
        winner = options[int(scores.argmax())]
        field = "residual" if which=="tree" else "morph"
        pack[field]=torch.tensor(winner,dtype=torch.float64)
        output = HERE/("tree.pt" if which=="tree" else "model.pt")
        if not output.exists():save_pt(output,pack)
        verify=load_pt(output)
        def same(a,b):
            if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
            return torch.equal(a,b) if torch.is_tensor(a) else a==b
        assert same(pack,verify)
        json_write(HERE/(which+"-freeze.json"),dict(model=output.name,sha256=digest(output),
                   winner=winner.tolist(),fit=digest(HERE/(which+"-fit.json")),select=digest(HERE/(stage+".json"))))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("sensor-demo","sensor-own","sensor-check","fit-sensor","tree-fit","tree-select","morph-fit","morph-select")
    parser.add_argument("stage",choices=("register","all",*stages))
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    sets,options=register()
    for stage in stages:
        if args.stage not in ("all",stage):continue
        if stage.startswith("sensor-"):sensor(stage,sets[stage],args.workers)
        elif stage=="fit-sensor":fit_sensor(sets)
        else:terminal(stage,sets[stage],np.asarray(options[stage.split("-")[0]],float),args.workers)

if __name__=="__main__":
    main()
