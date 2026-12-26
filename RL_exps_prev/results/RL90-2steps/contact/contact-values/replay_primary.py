"""Drive the published primary controller independently to terminal on every held map."""
from collections import Counter
import hashlib
import importlib.util
import json
import sys
import torch
from contact_banks import HERE,RUN,rows,put,sha
from contact_data import level
from maze.environment import Environment,Status

def replay(split):
    public=RUN/"contact/contact-values";seal=json.loads((public/"seal.json").read_bytes())
    assert all(sha((public/name).resolve())==digest for name,digest in seal["files"].items())
    spec=importlib.util.spec_from_file_location("published_primary_contact",public/"contact_policy.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    weights=(public/seal["weights"]).read_bytes();details=[];counts=Counter()
    for r in rows(split):
        model=mod.load(weights);env=Environment(level(r),health_period=2);actions=bytearray()
        while env.status is Status.RUNNING:
            move=model.choose(env.view);actions.append(mod.MOVES.index(move));env.step(move)
        exp=json.loads((HERE/split/(r["name"]+".json")).read_bytes())["arms"]["contact"]
        assert bytes(actions).hex()==exp["actions"] and env.status.name==exp["outcome"] and env.steps==exp["steps"]
        assert [*env.position,env.fuel,env.health]==exp["terminal"] and [env.refuels,env.repairs]==[exp["refuels"],exp["repairs"]]
        counts[env.status.name]+=1
        details.append(dict(name=r["name"],geometry=r["geometry"],status=env.status.name,steps=env.steps,
                            refuels=env.refuels,repairs=env.repairs,action_sha256=hashlib.sha256(actions).hexdigest()))
        for f in (mod.public,mod.ancestor.features,mod.ancestor.margin.observation,mod.ancestor.reference,mod.ancestor.margin.previous.baseline,mod.ancestor.margin.previous.inputs):
            f.cache_clear()
    put(HERE/(split+"-primary-replay.json"),dict(seal=sha(public/"seal.json"),n=len(details),counts=counts,
        steps=sum(x["steps"] for x in details),details=details))
    print(split,len(details),counts,flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    for split in sys.argv[1:]:replay(split)
