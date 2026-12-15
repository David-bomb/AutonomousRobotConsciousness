"""Run one-view deployment from A, compare every action and record the cold runtime closure."""
from hashlib import sha256
import json,sys
from pathlib import Path
from banks import HERE,ROOT,save

def digest(p):return sha256(p.read_bytes()).hexdigest()
def main():
    frozen=json.loads((HERE/'freeze.json').read_bytes());name=frozen['policy'];rows=list(map(json.loads,(HERE/'first-train.jsonl').read_bytes().splitlines()))
    expected={r['geometry']:r['runs'][name] for r in map(json.loads,(HERE/'held-first.jsonl').read_bytes().splitlines())};assert len(rows)==len(expected)==100
    touched=set();watch=True
    def audit(ev,args):
        if not watch or not args or not isinstance(args[0],str):return
        if ev=='ctypes.dlopen' or ev=='open' and args[0].lower().endswith(('.json','.pt','.dll','.bin','.npz')):touched.add(args[0])
    sys.addaudithook(audit)
    from terminal_entry import load
    c=load((HERE/'selection.json').read_bytes())
    from maze.environment import Environment,Status
    from maze.levels import Level
    from maze.interface import Move
    moves=tuple(Move);output=[];total=0
    with (HERE/'smoke.jsonl').open('w',encoding='utf8') as f:
        for r in rows:
            e=Environment(Level.parse('\n'.join([r['name'],f"{r['fuel']} {r['health']}",*r['grid']])),health_period=2);seq=bytearray()
            while e.status is Status.RUNNING:
                q=c.scores(e.view);assert q.shape==(8,);a=int(q.argmax());seq.append(a);e.step(moves[a])
            ref=expected[r['geometry']];assert seq.hex()==ref['actions'] and e.status.name==ref['outcome']
            item=dict(id=r['name'],name=r['name'],tier=r['tier'],family=r['family'],geometry=r['geometry'],outcome=e.status.name,
                steps=e.steps,refuels=e.refuels,repairs=e.repairs,position=e.position,fuel=e.fuel,health=e.health,actions=seq.hex(),actions_sha256=sha256(seq).hexdigest())
            f.write(json.dumps(item,separators=(',',':'))+'\n');f.flush();total+=len(seq);output.append(item)
            if len(output)%20==0:print('smoke',len(output),total,flush=True)
    watch=False;paths={Path(s).resolve() for s in touched};paths.update(Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m,'__file__',None) and str(m.__file__).endswith('.py'))
    runtime={}
    for p in paths:
        if (p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/'venv') or p.is_relative_to(HERE)) and p.is_file() and p.name not in ('banks.py','smoke.py'):
            key='local/'+p.relative_to(HERE).as_posix() if p.is_relative_to(HERE) else 'diplom/'+p.relative_to(ROOT).as_posix();runtime[key]=digest(p)
    import numpy,torch
    save(HERE/'smoke-summary.json',dict(n=len(output),actions=total,success=sum(x['outcome']=='SUCCESS' for x in output),smoke=digest(HERE/'smoke.jsonl'),source=digest(HERE/'first-train.jsonl'),
        freeze=digest(HERE/'freeze.json'),algorithm_matches_reference=len(rows),platform=dict(python=sys.version,numpy=numpy.__version__,torch=torch.__version__),runtime=dict(sorted(runtime.items()))))
    print('matched',len(rows),total,flush=True)
if __name__=='__main__':main()
