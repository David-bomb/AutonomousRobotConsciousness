"""Check the newest frozen development hundreds against overlapping study schedules."""
import json
from prepare_wave3 import HERE,digest,encode,put


def main():
    root=HERE.parent
    previous=json.loads((HERE/"parallel-bank-audit.json").read_bytes())
    earlier=set()
    for key in previous["sources"]:
        name,rel=key.split("/",1)
        study={"messages":"messages/gauge-message","second-contact":"service-sequence/second-contact",
               "delay":"time-reserve/delay-values","extended-fuel":"directions/family-mandatory-test"}[name]
        group,tag=study.split("/")
        path=root/("diplom-rl90-"+group)/tag/rel
        if not path.exists():path=HERE/study/rel
        assert digest(path)==previous["sources"][key][1]
        earlier.update(json.loads(line)["geometry"] for line in path.read_bytes().splitlines())
    for bank in previous["families"]:
        for path in (HERE/(bank+"-hold")).glob("block-*.jsonl"):
            earlier.update(json.loads(line)["geometry"] for line in path.read_bytes().splitlines())
    groups={
        "causal":(HERE/"capacity-causal-hold",("block-1.jsonl","block-2.jsonl")),
        "inpainting":(root/"diplom-rl90-inpainting/conditioned-layouts",("hold-1.jsonl","hold-2.jsonl","pick.jsonl")),
        "curriculum":(root/"diplom-rl90-curriculum/hard-terminal",("hold-1-maps.jsonl","hold-2-maps.jsonl","pick-maps.jsonl"))}
    excluded=len(earlier);new={};all_keys=set()
    for name,(folder,files) in groups.items():
        for filename in files:
            path=folder/filename
            if not path.is_file():path=HERE/folder.parent.name.removeprefix("diplom-rl90-")/folder.name/filename
            keys=[json.loads(line)["geometry"] for line in path.read_bytes().splitlines()];ids=set(keys)
            assert len(ids)==len(keys)==100 and ids.isdisjoint(earlier) and ids.isdisjoint(all_keys)
            new[name+"/"+filename]=dict(unique=len(ids),sha256=digest(path));all_keys.update(ids)
    put(HERE/"concurrent-map-separation.json",encode(dict(earlier=excluded,new=len(all_keys),overlap=0,files=new,
        previous=digest(HERE/"parallel-bank-audit.json"))))
    print(excluded,len(all_keys),flush=True)


if __name__=="__main__":main()
