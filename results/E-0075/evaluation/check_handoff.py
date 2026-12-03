"""Cross-check the author's independent transfer against the executed DP04 runtime and observer."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def main():
    handoff=read(BR/"handoff.json")
    pins=read(HERE/"DP04-pins.json")
    res=read(HERE/"DP04/result.json")
    obs=read(HERE/"DP04/observed-commands.json")
    assert handoff["selected"]==pins["selection"]["choice"] and handoff["sha"]==res["weight_sha256"]
    assert handoff["arm"]=="P" and handoff["K"]==8 and handoff["dev_sha"]==read(HERE/"DP04/inputs.json")["dev_sha256"]
    files=handoff["files"]
    verified={}
    for rel,digest in pins["runtime"].items():
        assert files[rel]==digest==sha(ROOT/rel)
        verified[rel]=digest
    ref=ROOT/handoff["reference"]
    assert sha(ref)==res["reference_sha256"] and files[handoff["reference"]]==sha(ref)
    assert (ROOT/handoff["weights"]).resolve()==(BR/pins["weights"]).resolve()
    for module,digest in read(HERE/"DP04/inputs.json")["physics"].items():
        assert files["maze/"+module+".py"]==digest
    totals=Counter()
    reasons=Counter()
    for r in map(json.loads,ref.read_bytes().splitlines()):
        reasons.update(r["reasons"])
        totals.update({k:r[k] for k in ("fallback_changed","fallback_steps")})
    assert dict(reasons)==obs["reasons"] and all(obs[k]==v for k,v in totals.items())
    data=dict(handoff_sha256=sha(BR/"handoff.json"),transfer_runtime=verified,checked_physics=5,
              author_observer_matched=dict(totals),dev_sha256=handoff["dev_sha"],reference_sha256=sha(ref))
    with (HERE/"DP04/handoff-audit.json").open("x",encoding="utf-8") as file:
        json.dump(data,file,indent=2)
    print(json.dumps({k:data[k] for k in ("handoff_sha256","author_observer_matched")}))
if __name__=="__main__":
    main()
