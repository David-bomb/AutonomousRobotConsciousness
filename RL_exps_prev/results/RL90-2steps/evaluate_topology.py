"""Apply the separate central transfer rule to the unchanged jointPlan candidate."""
import argparse
from importlib import import_module
import json
import os
import sys

from prepare_wave3 import DIP, HERE, ROOT, digest, encode, put
import wave9_journals as journals

PLAN = HERE / "topology-transfer-plan.json"


def controller():
    source = (HERE.parent/"diplom-rl90-transfer/topology/freeze-joint")
    if not source.is_dir():
        source = HERE/"transfer/topology/primary"
    plan = json.loads(PLAN.read_bytes())
    assert digest(source/"seal.json")==plan["lab_seal"]
    assert digest(DIP/"wave4/seal.json")==plan["base_seal"]
    seal = json.loads((source/"seal.json").read_bytes())
    for name,expected in seal["files"].items():
        assert digest(source/name)==expected,name
    for name,expected in json.loads((DIP/"wave4/seal.json").read_bytes())["files"].items():
        assert digest((DIP/"wave4"/name).resolve())==expected,name
    os.environ["DIPLOM_ROOT"]=str(ROOT)
    sys.path.insert(0,str(source.parent))
    return import_module(source.name+".topology").load()


def run(blocks,family="topology"):
    journals.check(family in ("topology",*journals.FAMILIES), f"Unknown candidate: {family}")
    if family=="topology":
        ctrl=controller()
        fingerprint=json.loads(PLAN.read_bytes())["lab_seal"]
    else:
        from prepare_wave9 import verify
        verify()
        fingerprint=digest(HERE/"wave9-candidates.json")
        ctrl=None
    sys.path.insert(0,str(ROOT))
    from maze.environment import Environment,Status
    from maze.levels import Level
    from maze.interface import Move
    moves=tuple(Move)
    out=HERE/("topology-central" if family=="topology" else "first-central/"+family)
    out.mkdir(exist_ok=True,parents=True)
    fresh = HERE/("development-new" if family=="topology" else "development-seven")
    manifest = json.loads((fresh/"manifest.json").read_bytes())["banks"]
    for label in blocks:
        journals.check(label in journals.LABELS,label)
        binding={}
        if family!="topology":
            bank,bank_hash=journals.bank(label)
            binding=journals.scope(family,label,bank_hash)
        elif label=="dev":
            source=ROOT/"results/E-0016/data/dev.jsonl"
            bank=journals.read_jsonl(source)
        else:
            source=fresh/f"block-{label}.jsonl"
            journals.check(digest(source)==manifest[source.name]["sha256"],source)
            bank=journals.read_jsonl(source)
        target=out/(label+".jsonl")
        def verified(raw):
            old=[json.loads(x) for x in raw.splitlines()]
            if binding:
                journals.validate(old,bank,binding,complete=False)
            else:
                journals.check([r["geometry"] for r in old]==[r["geometry"] for r in bank[:len(old)]],target)
                journals.check(all(r["seal"]==fingerprint for r in old),target)
            return old
        raw=target.read_bytes() if target.exists() else b""
        old=verified(raw)
        if len(old)==len(bank):
            print("Completed",label,flush=True)
            continue
        with journals.append_locked(target) as file:
            # Another writer may have completed rows between the read-only check and the lock.
            old=verified(file.read())
            if len(old)==len(bank):
                print("Completed",label,flush=True)
                continue
            score=ctrl.scores if ctrl is not None else journals.scorer(family)
            if old:
                file.seek(-1,os.SEEK_END)
                if file.read(1)!=b"\n":
                    file.write(b"\n")
            for item in bank[len(old):]:
                level=Level.parse("\n".join([item["name"],f'{item["fuel"]} {item["health"]}',*item["grid"]]))
                env=Environment(level,health_period=2)
                pair=(None,None)
                actions=bytearray()
                while env.status==Status.RUNNING:
                    view=env.view
                    scores=score(view,pair)
                    action=int(scores.argmax())
                    pair=view.fuel_distance,view.repair_distance
                    actions.append(action)
                    env.step(moves[action])
                record=dict(id=item["name"],geometry=item["geometry"],outcome=env.status.name,steps=env.steps,
                            refuels=env.refuels,repairs=env.repairs,actions=actions.hex(),seal=fingerprint,**binding)
                file.write((json.dumps(record,separators=(",",":"))+"\n").encode("utf8"))
                file.flush()
        print("Completed",label,flush=True)


def compare(family="topology", *, save=True):
    journals.check(family in ("topology",*journals.FAMILIES),f"Unknown candidate: {family}")
    if family in journals.FAMILIES:
        from prepare_wave9 import verify
        verify()
    out=HERE/("topology-central" if family=="topology" else "first-central/"+family)
    scores={}
    for label in ["dev","1","2","3","4"]:
        a=journals.read_jsonl(out/(label+".jsonl"))
        if family in journals.FAMILIES:
            maps,bank_hash=journals.bank(label)
            journals.validate(a,maps,journals.scope(family,label,bank_hash),complete=True)
        journals.check(len(a)==len({r["geometry"] for r in a})==100,(family,label))
        won=sum(r["outcome"]=="SUCCESS" for r in a)
        if label=="dev":
            scores["dev"]=won
            continue
        baseline=journals.read_jsonl(HERE/("fresh-runs" if family=="topology" else "fresh-seven-runs")/"wave4-0"/f"block-{label}.jsonl")
        if family in journals.FAMILIES:
            journals.validate(baseline,maps,journals.scope("wave4",label,bank_hash),complete=True)
        b={r["geometry"]:r for r in baseline}
        journals.check(len(baseline)==len(b) and {r["geometry"] for r in a}==b.keys(),(family,label,"baseline"))
        difference=[(r["outcome"]=="SUCCESS")-(b[r["geometry"]]["outcome"]=="SUCCESS") for r in a]
        scores[label]=dict(candidate=won,baseline=sum(r["outcome"]=="SUCCESS" for r in b.values()),
                           rescued=difference.count(1),lost=difference.count(-1),change=sum(difference))
    diff=[scores[str(i)]["change"] for i in range(1,5)]
    report=dict(plan=digest(PLAN if family=="topology" else HERE/"wave9-plan.json"),
                scores=scores,promoted=scores["dev"]>=87 and min(diff)>=-4 and sum(diff)>=4)
    if save:
        put(out/"decision.json",encode(report))
    print(report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("blocks",help="Comma-separated dev,1,2,3,4 or compare")
    p.add_argument("--family",choices=("topology","first","combined"),default="topology")
    arg=p.parse_args()
    if arg.blocks=="compare":compare(arg.family)
    else:run(arg.blocks.split(","),arg.family)
