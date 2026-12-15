"""Evaluate the same frozen entry on its four replication banks and dev, then independently replay."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from zipfile import ZipFile,ZIP_DEFLATED
from composition_entry import load,modules,verify_sources
from prepare_wave3 import HERE,ROOT,digest,encode,put
from compare_probe import trial
from transfer_selected import decide

FAMILY="composition"
BANKS="transfer-banks-88"
REG=HERE/"wave88-candidates.json"
PRIMARY=HERE/"composition-registration.json"


def register():
    report=HERE/"composition-decision.json";audit=json.loads(report.read_bytes())
    assert audit["qualified"] and audit["registration"]==digest(PRIMARY)
    assert verify_sources()==json.loads(PRIMARY.read_bytes())["sources"]
    files=[PRIMARY,report,HERE/"composition-transfer-plan.json",HERE/"composition_entry.py",
           HERE/"compare_probe.py",HERE/"replicate_composition.py",HERE/"transfer_selected.py",
           HERE/BANKS/"manifest.json",HERE/BANKS/"concurrent-separation.json"]
    put(REG,encode(dict(family=FAMILY,files={p.relative_to(HERE).as_posix():digest(p) for p in files})))


class Controllers:
    def __init__(self):
        self.frozen=load(PRIMARY.read_bytes())

    def scores(self,v,pair,mode):
        if mode=="first":return modules()[0].runtime.scores(v,pair)
        assert mode==FAMILY
        self.frozen.previous=pair
        return self.frozen.scores(v)


def run(block):
    for n,h in json.loads(REG.read_bytes())["files"].items():assert digest(HERE/n)==h,n
    trial(block,Controllers(),("first",FAMILY),BANKS,"transfer-runs-88",REG.name)


def audit():
    from audit_fuel_gradient import Board,Trip
    from collections import Counter
    measures={};paths=[]
    for block in ("dev","1","2","3","4"):
        maps=ROOT/"results/E-0016/data/dev.jsonl" if block=="dev" else HERE/BANKS/f"block-{block}.jsonl"
        counter=Counter()
        for row in map(json.loads,maps.read_bytes().splitlines()):
            b=Board(row);p=HERE/"transfer-runs-88"/block/(row["name"]+".json")
            r=json.loads(p.read_bytes());assert r["geometry"]==row["geometry"] and r["registration"]==digest(REG)
            paths.append(p);cache={}
            for k,log in r["runs"].items():
                key=log["actions"]
                if key not in cache:
                    t=Trip(b)
                    for a in bytes.fromhex(key):t.step(a)
                    cache[key]=t;counter["actions"]+=t.n
                assert all(log[n]==cache[key].verdict()[n] for n in ("steps","refuels","repairs","outcome"))
                counter[k]+=int(log["outcome"]=="SUCCESS")
        measures[block]=counter
    archive=HERE/"composition-transfer-trips.zip"
    if not archive.exists():
        with ZipFile(archive,"w",compression=ZIP_DEFLATED) as z:
            for p in paths:z.write(p,p.relative_to(HERE/"transfer-runs-88"))
    with ZipFile(archive) as z:
        for p in paths:assert z.read(p.relative_to(HERE/"transfer-runs-88").as_posix())==p.read_bytes()
    put(HERE/"composition-transfer-audit.json",encode(dict(measures=measures,archive=digest(archive),registration=digest(REG))))
    decide(88,FAMILY)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("register","run","audit"))
    parser.add_argument("--workers",type=int,default=2);args=parser.parse_args()
    if args.stage=="register":register()
    elif args.stage=="audit":audit()
    else:
        with ProcessPoolExecutor(args.workers) as pool:list(pool.map(run,("dev","1","2","3","4")))
        audit()
