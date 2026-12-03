"""Choose only on the recorded calibration trips and seal the ordinary-observation controller."""
from hashlib import sha256
import json
from banks import HERE,save
def main():
    assert not (HERE/"freeze.json").exists()
    stats=json.loads((HERE/"cal-candidates.summary.json").read_bytes())
    choices=[n for n in stats if n.split("-")[0] in ("inv","rank")]
    def key(n):
        a=stats[n]
        return (-a["rescued"]+a["lost"],a["lost"],a["edited"],a["changes"],n)
    candidate=min(choices,key=key);mode=candidate.split("-")[0]
    files=["inverse_policy.py","runtime_local.py","model.py","history.py","reverse.cpp","reverse2.dll","features.py",mode+".pt"]
    if mode=="rank":files+=["rank.py","origin-rank.pt"]
    digest=lambda p:sha256((HERE/p).read_bytes()).hexdigest()
    frozen=dict(candidate=candidate,runtime={f:digest(f) for f in files},source_registration=digest("registration.json"),
                banks=digest("bank-audit.json"),selection=digest("cal-candidates.summary.json"),
                parent="a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca")
    save(HERE/"freeze.json",frozen);print(candidate,digest("freeze.json"),flush=True)
if __name__=="__main__":main()
