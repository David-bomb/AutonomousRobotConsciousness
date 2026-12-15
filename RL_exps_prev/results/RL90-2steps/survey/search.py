"""Search early-action corrections by full episodes on train. Dev accepts a frozen configuration."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys
NEW_POLICIES={"frontier":"frontier_model","descent":"descent_policy","atlas":"global_atlas","rotor":"rotor_policy","orientation":"orientation_policy","rotor-return":"rotor_return_policy","passage":"passage_policy","initial-scenario":"initial_scenarios","lattice":"motif_routes"}
NEW_POLICIES["decision-tree"]="feedback_tree"
NEW_POLICIES["early-physical"]="early_physical_policy"
NEW_POLICIES["resource-sensitivity"]="resource_sensitivity"
NEW_POLICIES["automaton-tutor"]="tutor_student"
NEW_POLICIES["recovery"]="recovery_student"
NEW_POLICIES["twin-student"]="twin_student"
NEW_POLICIES["second-leg"]="second_leg"
NEW_POLICIES["landmark-router"]="landmark_router"
NEW_POLICIES["fuel-gradient"]="fuel_walk_policy"
NEW_POLICIES["walk-grammar"]="walk_grammar"
NEW_POLICIES["budget-risk"]="budget_risk"
NEW_POLICIES["exit-distribution"]="exit_distribution"
NEW_POLICIES["first-refuel"]="first_refuel_policy"
NEW_POLICIES["mixed-budget"]="mixed_budget"
NEW_POLICIES["capacity-policy"]="capacity_policy"
NEW_POLICIES["capacity-causal"]="capacity_causal"
NEW_POLICIES["observable-lookahead"]="observable_policy"
NEW_POLICIES["early-probe"]="probe_student"
NEW_POLICIES["density-worlds"]="density_policy"
NEW_POLICIES["sequential-returns"]="sequential_policy"
NEW_POLICIES["pocket-policy"]="pocket_policy"
NEW_POLICIES["early-pocket"]="early_pocket"
NEW_POLICIES["fuel-repair-bridge"]="fuel_repair_bridge"
NEW_POLICIES["necessary-order"]="necessary_order"
NEW_POLICIES["credit-return"]="credit_policy"
NEW_POLICIES["exit-frontier"]="frontier_return_policy"
NEW_POLICIES["combined-credit"]="combined_credit_policy"
GROUPED=("composed","opening","paired","switch","grammar","advantage","field","group","navigator",*NEW_POLICIES)
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from policy import HERE,ROOT,MOVES,archive_scores
from path_model import PathHead,data
from maze.environment import Environment,Status
from maze.levels import Level
sys.path.insert(0,str(HERE.parent/"departure"))
from departure_v2 import load as load_departure

@lru_cache(1)
def late():
    version=os.environ.get("RL90_DEPARTURE","v2")
    if version=="portal":
        from release_portal import load
        return load()
    if version=="phase":
        from phase_policy import load
        return load(HERE.parent/"departure/train-phase-weights.json")
    return load_departure()

@lru_cache(4096)
def late_fields(v):
    return late().decide(v)

@lru_cache(1)
def head():
    return PathHead(HERE/os.environ.get("RL90_PATH_HEAD","path-head.pt"))

@lru_cache(8192)
def posteriors(v,pair):
    return head().estimate(v,pair)

def candidates():
    # Mixtures are defined before physical rewards. Archive action provides a reference option.
    result=[(0.,0.,0.,0.,0.,0.)]
    for slack in (2.,6.,14.):
        for bias,gradient in ((.27,1.1),(.55,1.35),(.8,1.7)):
            result.append((slack,bias,gradient,.4,.18,.0))
    result.extend([(9,.40,1.1,.5,.20,.38),(6,.60,1.55,.7,.12,.60),
                   (16,.65,1.35,.6,.20,.45),(9,.52,.8,.7,.3,.80)])
    return result

def early(v,pair,config):
    mask,own,viable,preference,gradient=posteriors(v,pair)
    slack_limit,bias,grad_weight,viability_weight,pref_weight,order_weight=config
    if not bias:
        return archive_scores(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance],float)
    stock=np.array([v.fuel,2*v.health-1],float)
    slack=stock-d
    # Two-service route via the current cell bounds the cost of reaching the second one.
    guaranteed=stock[::-1]-2*d-d[::-1]
    priority=-slack/5
    if order_weight:
        priority+=order_weight*np.clip(guaranteed/8,-3,3)
    priority[d==0]=-100
    k=int(priority.argmax())
    if slack[k]>slack_limit and not order_weight:
        return archive_scores(v,pair)
    mix=np.exp(np.clip(priority-priority.max(),-30,0));mix/=mix.sum()
    p=np.exp((preference-preference[mask].max()).clip(-20,0))
    score=grad_weight*(gradient@mix)+viability_weight*viable+pref_weight*p
    score[own]+=bias
    return np.where(mask,score,-1e6)

def drive(job):
    row,ids,split,method,version=job
    score_early,options=early,candidates
    if method=="spatial":
        from spatial_policy import scores as score_early,options
    elif method=="fusion":
        from fusion import scores as score_early,options
    elif method=="mission":
        from mission import scores as score_early,options
    elif method=="belief":
        from belief import scores as score_early,options
    elif method=="panel":
        from panel import scores as score_early,options
    elif method=="actor":
        from rollout_actor import scores as score_early,options
    elif method=="terrain":
        from terrain_policy import scores as score_early,options
    elif method=="homing":
        from homing import scores as score_early,options
    elif method=="rescue":
        from rescue_model import scores as score_early,options
    elif method=="returns":
        from return_mix import scores as score_early,options
    elif method=="risk":
        from risk_model import scores as score_early,options
    elif method=="option":
        from option_gate import mode,action_scores,options
    elif method=="exit":
        from exit_route import scores as score_early,options
    elif method=="origin":
        from origin_routes import scores as score_early,options
    elif method=="identity":
        from identity_policy import scores as score_early,options
    elif method=="composed":
        from composed import scores as composed_scores,options
    elif method=="vector":
        from vector_policy import scores as score_early,options
    elif method=="opening":
        from opening_model import scores as composed_scores,options
    elif method=="paired":
        from counterfactual_actor import scores as composed_scores,options
    elif method=="switch":
        from physical_switch import scores as composed_scores,options
    elif method=="grammar":
        from grammar_policy import scores as composed_scores,options
    elif method=="advantage":
        from advantage_update import scores as composed_scores,options
    elif method=="field":
        from field_policy import scores as composed_scores,options
    elif method=="group":
        from group_policy import scores as composed_scores,options
    elif method=="navigator":
        from reconstructed_mode import scores as composed_scores,options
    elif method in NEW_POLICIES:
        module=import_module(NEW_POLICIES[method])
        composed_scores,options=module.scores,module.options
    guard=os.environ.get("RL90_GUARD","none")
    if guard!="none":
        from guard_policy import filter_scores
    lvl=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
    folder=HERE/"action-search"/version/split
    if method in GROUPED and os.environ.get("RL90_GROUPED")=="1":
        from grouped_search import drive as share
        extra=None if guard=="none" else lambda v,pair,q:filter_scores(v,pair,q,guard)
        share(Environment(lvl,health_period=2),row,ids,method,options(),composed_scores,folder,extra)
        return row["name"]
    for i in ids:
        dst=folder/f'{row["name"]}.{i}.json'
        if dst.exists():continue
        env=Environment(lvl,health_period=2);pair=(None,None);log=bytearray();first=None
        while env.status==Status.RUNNING:
            v=env.view
            if method in GROUPED:
                scores,active=composed_scores(v,pair,options()[i])
                if first is None and active:first=env.steps
            elif method=="option":
                scores,active=action_scores(v,pair,mode(v,options()[i]))
                if first is None and active:first=env.steps
            else:
                scores=late_fields(v)
                if scores is None: scores=score_early(v,pair,options()[i])
                elif first is None:first=env.steps
            if guard!="none":scores=filter_scores(v,pair,scores,guard)
            a=int(scores.argmax());log.append(a)
            pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
        record=dict(id=row["name"],geometry=row["geometry"],tier=row["tier"],config=i,
                    outcome=env.status.name,steps=env.steps,activated=first,refuels=env.refuels,
                    repairs=env.repairs,actions=log.hex())
        temp=dst.with_suffix(".tmp");temp.write_text(json.dumps(record,separators=(",",":")),encoding="utf8");temp.replace(dst)
    return row["name"]

def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["fit","pick","dev","reserve-a","reserve-b","reserve-c","reserve-d","reserve-e","reserve-f"])
    p.add_argument("--ids",default="all");p.add_argument("--count",type=int,default=100)
    p.add_argument("--workers",type=int,default=2);p.add_argument("--method",choices=["paths","spatial","fusion","mission","belief","panel","actor","terrain","homing","rescue","returns","risk","option","exit","origin","identity","vector",*GROUPED],default="paths");opts=p.parse_args()
    options=candidates
    version=Path(os.environ.get("RL90_PATH_HEAD","path-head.pt")).stem
    if opts.method=="spatial":
        from spatial_policy import options
        version=Path(os.environ.get("RL90_IMAGE_MODEL","spatial.pt")).stem
    elif opts.method=="fusion":
        from fusion import options
        source=Path(os.environ.get("RL90_FUSION_PATH","path-pilot.pt")).stem
        image=Path(os.environ.get("RL90_IMAGE_MODEL","spatial.pt")).stem
        version=f"fusion-{source}-{image}"
    elif opts.method=="mission":
        from mission import options
        source=Path(os.environ.get("RL90_FUSION_PATH","path-pilot.pt")).stem
        image=Path(os.environ.get("RL90_IMAGE_MODEL","spatial.pt")).stem
        version=f"mission-{source}-{image}"
    elif opts.method=="belief":
        from belief import options
        version="belief-"+Path(os.environ.get("RL90_FUSION_PATH","path-pilot.pt")).stem
    elif opts.method=="panel":
        from panel import options
        version="panel"
    elif opts.method=="actor":
        from rollout_actor import options
        version=Path(os.environ.get("RL90_ACTOR","episode-actor.pt")).stem
    elif opts.method=="terrain":
        from terrain_policy import options
        version="terrain-"+Path(os.environ.get("RL90_FUSION_PATH","path-pilot.pt")).stem+"-"+Path(os.environ.get("RL90_IMAGE_MODEL","spatial.pt")).stem
    elif opts.method=="homing":
        from homing import options
        version="homing-"+Path(os.environ.get("RL90_FUSION_PATH","path-pilot.pt")).stem+"-"+Path(os.environ.get("RL90_IMAGE_MODEL","spatial.pt")).stem
    elif opts.method=="rescue":
        from rescue_model import options
        version=Path(os.environ.get("RL90_RESCUE","rescue.pt")).stem
    elif opts.method=="returns":
        from return_mix import options
        version="return-mix-"+Path(os.environ.get("RL90_FUSION_PATH","path-pilot.pt")).stem
    elif opts.method=="risk":
        from risk_model import options
        version="fork-risk"
    elif opts.method=="option":
        from option_gate import options
        version=Path(os.environ.get("RL90_OPTION","options-fitted.json")).stem
    elif opts.method=="exit":
        from exit_route import options
        version="exit-range"
    elif opts.method=="origin":
        from origin_routes import options
        version="origin-posterior"
    elif opts.method=="identity":
        from identity_policy import options
        version="individual-targets"
    elif opts.method=="composed":
        from composed import options
        version="composed"
    elif opts.method=="vector":
        from vector_policy import options
        version=Path(os.environ.get("RL90_VECTOR","vector-actor.pt")).stem
    elif opts.method=="opening":
        from opening_model import options
        version="opening"
    elif opts.method=="paired":
        from counterfactual_actor import options
        version="paired-actor"
    elif opts.method=="switch":
        from physical_switch import options
        version="physical-switch"
    elif opts.method=="grammar":
        from grammar_policy import options
        version="path-grammar"
    elif opts.method=="advantage":
        from advantage_update import options
        version="advantage"
    elif opts.method=="field":
        from field_policy import options
        version="field"
    elif opts.method=="group":
        from group_policy import options
        version="group"
    elif opts.method=="navigator":
        from reconstructed_mode import options
        version="navigator"
    elif opts.method in NEW_POLICIES:
        options=import_module(NEW_POLICIES[opts.method]).options
        version=opts.method
    if os.environ.get("RL90_DEPARTURE","v2")!="v2":
        version+="-"+os.environ["RL90_DEPARTURE"]
    if os.environ.get("RL90_GUARD","none")!="none":
        version+="-guard"+os.environ["RL90_GUARD"]
    bank=ROOT/("results/E-0016/sequence/spatial/large.jsonl" if opts.split.startswith("reserve-") else
               "results/E-0016/data/dev.jsonl" if opts.split=="dev" else "results/E-0016/data/train.jsonl")
    rows=[json.loads(s) for s in bank.read_bytes().splitlines()]
    offset={"fit":0,"dev":0,"pick":100,"reserve-a":9000,"reserve-b":9100,"reserve-c":9200,"reserve-d":9300,
            "reserve-e":9400,"reserve-f":10900}[opts.split]
    selected=[rows[offset+25*t+j] for j in range(25) for t in range(4)][:opts.count]
    ids=list(range(len(options()))) if opts.ids=="all" else list(map(int,opts.ids.split(",")))
    folder=HERE/"action-search"/version/opts.split
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(r,ids,opts.split,opts.method,version) for r in selected if any(not(folder/f'{r["name"]}.{i}.json').exists() for i in ids)]
    manager=ProcessPoolExecutor(opts.workers) if opts.workers>1 else nullcontext(None)
    with manager as pool:
        for i,_ in enumerate(pool.map(drive,jobs) if pool else map(drive,jobs),1):
            if i%5==0:print("completed",i,flush=True)
    summary={}
    for i in ids:
        items=[json.loads((folder/f'{r["name"]}.{i}.json').read_bytes()) for r in selected]
        summary[i]=dict(wins=sum(r["outcome"]=="SUCCESS" for r in items),entered=sum(r["activated"] is not None for r in items),
                        total=len(items),outcomes=dict(Counter(r["outcome"] for r in items)),parameters=options()[i])
    name=f'scores-{opts.count}-'+"-".join(map(str,ids))+".json"
    (folder/name).write_text(json.dumps(summary,indent=2),encoding="utf8")
    print({k:(v["wins"],v["entered"]) for k,v in summary.items()},flush=True)
if __name__=="__main__":main()
