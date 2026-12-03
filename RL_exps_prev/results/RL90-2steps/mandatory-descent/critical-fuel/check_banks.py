from itertools import islice
from pathlib import Path
import hashlib,json
from common import HERE,DIP,LAB,read,write,sha
from ledger import fingerprint

def main():
    central=LAB/"projects/diplom-rl90";own=set((HERE/"geometry.txt").read_text().splitlines())
    denied=set((HERE/"excluded.txt").read_text().splitlines());assert len(own)==4300 and not own&denied
    need=read(central/"extra-map-separation-necessary-order.json");actual=read(central/"extra-map-separation-composition.json")
    assert all(actual["blocks"].get(k)==record for k,record in need["blocks"].items())
    path=DIP/"results/E-0016/sequence/spatial/large.jsonl"
    with path.open("rb") as f:teacher=[json.loads(b) for b in islice(f,600)]
    teaching={r["geometry"] if "geometry" in r else fingerprint(r["grid"]) for r in teacher}
    assert len(teacher)==600 and not own&teaching
    later={};also=set()
    for folder,ids in (("transfer-banks-88",range(1,5)),("credit-return-hold",range(1,3))):
        for i in ids:
            p=central/folder/f"block-{i}.jsonl"
            with p.open("rb") as f:geos={json.loads(line)["geometry"] for line in f}
            assert len(geos)==100 and not own&geos and not also&geos
            also.update(geos);later[p.relative_to(central).as_posix()]=sha(p)
    idx=LAB/"projects/diplom-rl90-raw-replication/raw-h24/geometry.txt";raw=set(idx.read_text().splitlines());assert len(raw)==600 and not own&raw
    write(HERE/"cross-check.json",dict(own=len(own),own_sha=sha(HERE/"geometry.txt"),prior=len(denied),prior_common=len(own&denied),
        teacher_rows=len(teacher),teacher_unique=len(teaching),teacher_in_exclusions=len(denied&teaching),teacher_common=len(own&teaching),
        teacher_geometry_sha=hashlib.sha256(("\n".join(sorted(teaching))+"\n").encode()).hexdigest(),
        necessary_blocks=len(need["blocks"]),composition_blocks=len(actual["blocks"]),necessary_entries_preserved=True,
        raw_600_sha=sha(idx),raw_common=len(own&raw),new_central=sorted(later),new_central_file_sha=later,central_common=len(own&also)))
    print("geometry-only audit",len(teaching),len(denied&teaching),len(also),len(raw),flush=True)
if __name__=="__main__":main()
