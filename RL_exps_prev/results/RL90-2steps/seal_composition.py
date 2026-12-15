"""Register the independently reproduced composition and every deployed constituent dependency."""
import json
import os
from composition_entry import verify_sources
from dev_receipt import main as dev_receipt
from prepare_wave3 import DIP,HERE,ROOT,digest,encode,put


def main():
    tag="wave88";folder=HERE/tag;target=DIP/tag
    decision=json.loads((HERE/"wave88-decision.json").read_bytes())
    replay=json.loads((HERE/"composition-transfer-audit.json").read_bytes())
    assert decision["promoted"]=="composition" and decision["parent_dev_exact"]==100
    assert all(v["candidate"]==replay["measures"][k]["composition"] for k,v in decision["scores"].items())
    folder.mkdir(exist_ok=True);files={};extra={}
    def add(table,path,checksum):
        key=os.path.relpath(path.resolve(),target).replace(os.sep,"/")
        assert table.get(key,checksum)==checksum,(key,table.get(key),checksum)
        table[key]=checksum
    for name,h in verify_sources().items():
        path=DIP/name;spec=json.loads(path.read_bytes());add(files,path,h)
        for n,v in spec["files"].items():add(files,path.parent/n,v)
        for n,v in spec.get("parent_files",{}).items():add(files,ROOT/n,v)
        for n,v in spec.get("extra_train",{}).items():add(extra,path.parent/n,v)
    for f in ("wave9/seal.json",):
        path=DIP/f;spec=json.loads(path.read_bytes());add(files,path,digest(path))
        for n,v in spec["files"].items():add(files,path.parent/n,v)
        for n,v in spec["extra_train"].items():add(extra,path.parent/n,v)
    for directory,names in (("belief-rollout/closed-loop-worlds",("pick-maps.jsonl","first-maps.jsonl","second-maps.jsonl")),
                            ("capacity-filter/paired-history",("hold-1.jsonl","hold-2.jsonl","causal.jsonl"))):
        for n in names:
            p=DIP/directory/n;add(extra,p,digest(p))
    for directory in ("composition-hold","transfer-banks-88"):
        for p in (HERE/directory).glob("block-*.jsonl"):add(extra,DIP/directory/p.name,digest(p))
    for name,origin in (("composition_entry.py",HERE/"composition_entry.py"),("selection.json",HERE/"composition-registration.json")):
        put(folder/name,origin.read_bytes());files[name]=digest(folder/name)
    put(folder/"seal.json",encode(dict(entry="composition_entry",weights="selection.json",pythonpath=["."],files=files,extra_train=extra)))
    dev_receipt(88)
    print(digest(folder/"seal.json"),len(files),len(extra),flush=True)

if __name__=="__main__":main()
