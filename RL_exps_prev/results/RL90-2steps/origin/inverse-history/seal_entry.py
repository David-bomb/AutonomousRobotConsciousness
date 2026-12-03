"""Build a central-compatible manifest from the original seal and actual cold runtime access."""
from hashlib import sha256
from pathlib import Path
import json
import os
from banks import HERE,ROOT,SUITE,save
def digest(p):return sha256(p.read_bytes()).hexdigest()
def main():
    dest=SUITE/"origin/inverse-history";parent=SUITE/"wave9"
    inherited=json.loads((parent/"seal.json").read_bytes());frozen=json.loads((HERE/"freeze.json").read_bytes())
    checked=json.loads((HERE/"smoke-summary.json").read_bytes());files={}
    assert digest(parent/"seal.json")==frozen["parent"]
    def inherited_path(p,h):
        p=p.resolve();assert p.is_relative_to(ROOT) and digest(p)==h,p
        files[os.path.relpath(p,dest).replace("\\","/")]=h
    for name,h in inherited["files"].items():inherited_path(parent/name,h)
    inherited_path(parent/"seal.json",frozen["parent"])
    for name,h in frozen["runtime"].items():assert digest(HERE/name)==h;files[name]=h
    for n in ("freeze.json","selection.json","inverse_entry.py"):files[n]=digest(HERE/n)
    for name,h in checked["runtime"].items():
        prefix,key=name.split("/",1)
        if prefix=="local":
            assert digest(HERE/key)==h;files[key]=h
        else:inherited_path(ROOT/key,h)
    extra={os.path.relpath((parent/n).resolve(),dest).replace("\\","/"):h for n,h in inherited["extra_train"].items()}
    for n in ("first-train.jsonl","second-train.jsonl"):extra[n]=digest(HERE/n)
    obj=dict(entry="inverse_entry",weights="selection.json",pythonpath=["."],files=dict(sorted(files.items())),extra_train=extra,
             research_freeze=digest(HERE/"freeze.json"),parent_seal=frozen["parent"],smoke=dict(source="first-train.jsonl",sequences="smoke.jsonl",
             sha256=checked["smoke"],n=checked["n"],actions=checked["actions"]))
    save(HERE/"seal.json",obj);print("standard seal",digest(HERE/"seal.json"),len(files),"runtime files",flush=True)
if __name__=="__main__":main()
