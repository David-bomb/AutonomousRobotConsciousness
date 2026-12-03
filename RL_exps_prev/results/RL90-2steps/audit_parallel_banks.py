"""Check newly registered physical evaluation banks against concurrently generated training maps."""
from collections import Counter
import json
from prepare_wave3 import HERE,digest,encode,put

def main():
    groups={
        "messages":(HERE.parent/"diplom-rl90-messages/gauge-message",("hold-*.jsonl","pick.jsonl")),
        "second-contact":(HERE.parent/"diplom-rl90-service-sequence/second-contact",("*-maps.jsonl",)),
        "delay":(HERE.parent/"diplom-rl90-time-reserve/delay-values",("*-maps.jsonl","fresh/train-*.jsonl","fresh/valid-*.jsonl")),
        "extended-fuel":(HERE.parent/"diplom-rl90-directions/family-mandatory-test",("*.jsonl",))}
    forbidden=set();sources={}
    for label,(root,patterns) in groups.items():
        if not root.is_dir():
            alt={"messages":"messages/gauge-message","second-contact":"service-sequence/second-contact",
                 "delay":"time-reserve/delay-values","extended-fuel":"directions/family-mandatory-test"}
            root=HERE/alt[label]
        for pattern in patterns:
            for path in sorted(root.glob(pattern)):
                keys=set()
                for line in path.read_bytes().splitlines():
                    row=json.loads(line)
                    if "grid" in row:keys.add(row["geometry"])
                if keys:
                    forbidden.update(keys);sources[label+"/"+path.relative_to(root).as_posix()]=[len(keys),digest(path)]
    out={}
    for name in ("capacity-policy","mixed-budget","origin-policy"):
        folder=HERE/(name+"-hold");ids=set()
        for file in sorted(folder.glob("block-*.jsonl")):
            bank={json.loads(s)["geometry"] for s in file.read_bytes().splitlines()}
            assert len(bank)==100 and ids.isdisjoint(bank);ids.update(bank)
        assert len(ids)==200 and ids.isdisjoint(forbidden)
        out[name]=dict(geometries=len(ids),overlaps=len(ids&forbidden),manifest=digest(folder/"manifest.json"))
    put(HERE/"parallel-bank-audit.json",encode(dict(sources=sources,unique_other_geometries=len(forbidden),families=out)))
    print(len(forbidden),len(sources),out,flush=True)

if __name__=="__main__":main()
