"""Read a canonical deployed entry in a new interpreter and reproduce ten complete trips per arm."""
import importlib.util,json,sys
from pathlib import Path
from banks import HERE,DIP,SUITE,lines,digest,save
sys.path.insert(0,str(DIP))
from maze.environment import Environment,Status
from maze.levels import Level
from maze.interface import Move
MOVES=tuple(Move)
def env(r):return Environment(Level.parse('\n'.join([r['name'],f'{r["fuel"]} {r["health"]}',*r['grid']])),health_period=2)
def main():
    dst=SUITE/'directions/family-fuel';spec=importlib.util.spec_from_file_location('cold_diplom_family_fuel',dst/'fuel_entry.py');entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry);maps=lines(dst/'first-maps.jsonl');gold=lines(dst/'smoke-first.jsonl');indices=list(range(0,100,10));checks={}
    for name,selection in [('family','selection.json'),('ordinary','ordinary-selection.json')]:
        c=entry.load((dst/selection).read_bytes());n=0
        for i in indices:
            e=env(maps[i]);aa=bytearray()
            while e.status==Status.RUNNING:
                action=int(c.scores(e.view).argmax());aa.append(action);e.step(MOVES[action])
            assert [e.status.name,aa.hex()]==gold[i]['arms'][name];n+=len(aa)
        checks[name]=n
    save(HERE/'cold-check.json',dict(destination=str(dst),indices=indices,actions=checks,seal=digest(dst/'seal.json'),ordinary_seal=digest(dst/'ordinary-seal.json')));print('cold exact',checks,flush=True)
if __name__=='__main__':main()
