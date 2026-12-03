"""Evaluate each ordinary entry independently at every step, interleaved only for pure memoization."""
import argparse,json,sys
from register_test import HERE,DIP,save,digest,lines
sys.path.insert(0,str(DIP))
from maze.environment import Environment,Status
from maze.levels import Level
from maze.interface import Move
from entry_test import load
MOVES=tuple(Move)
def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args();bank='first';rr=lines(HERE/(bank+'-maps.jsonl'));ref=lines(HERE/(bank+'-routes.jsonl'));f=json.loads((HERE/'freeze.json').read_bytes());controllers={n:load((HERE/('selection.json' if n=='family' else n+'-selection.json')).read_bytes()) for n in ('family','ordinary','proof')};dst=HERE/'smoke';dst.mkdir(exist_ok=True)
    for i in range(a.start,100,a.stride):
        loc=dst/f'{i:03}.json'
        if loc.exists():continue
        r=rr[i];level=Level.parse('\n'.join([r['name'],f'{r["fuel"]} {r["health"]}',*r['grid']]));en={n:Environment(level,health_period=2) for n in controllers};raw={n:bytearray() for n in en};expected={n:bytes.fromhex(ref[i]['trips']['proof' if n=='proof' else n+'-'+f['preset']]['actions']) for n in en}
        while any(e.status==Status.RUNNING for e in en.values()):
            for n,e in en.items():
                if e.status!=Status.RUNNING:continue
                act=int(controllers[n].scores(e.view).argmax());assert act==expected[n][len(raw[n])],(i,n,len(raw[n]));raw[n].append(act);e.step(MOVES[act])
        assert all(bytes(raw[n])==expected[n] for n in en);loc.write_text(json.dumps(dict(index=i,geometry=r['geometry'],arms={n:[e.status.name,raw[n].hex()] for n,e in en.items()}),separators=(',',':')))
        if i%20 in (0,1):print('ABI',i,flush=True)
if __name__=='__main__':main()
