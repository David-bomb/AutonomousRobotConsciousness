"""Trace actual project-local imports and assets touched by both normal entries in a fresh process."""
import json,os,sys
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'));seen=set()
def audit(event,args):
    if event not in ('open','ctypes.dlopen') or not args or not isinstance(args[0],str):return
    p=Path(args[0])
    if p.suffix.lower() not in {'.pt','.dll','.json','.npz','.txt','.bin','.npy'}:return
    if p.is_absolute() and (p.is_relative_to(ROOT/'results/RL90-2steps') or p.parent==HERE):seen.add(p)
sys.addaudithook(audit)
from banks import lines,save,digest
from fuel_entry import load
def main():
    f=json.loads((HERE/'freeze.json').read_bytes());src=lines(HERE/'pick-maps.jsonl');ref=lines(HERE/'pick-routes.jsonl');indices={i for i,z in enumerate(ref) if any(z['trips'][n+'-'+f['preset']]['changes'] for n in ('ordinary','family'))}|{0};indices=sorted(indices);counts={};controllers={arm:load((HERE/name).read_bytes()) for arm,name in [('family','selection.json'),('ordinary','ordinary-selection.json')]}
    before=set(sys.modules)
    from physical import env,MOVES,Status
    harness_modules=set(sys.modules)-before
    for arm,name in [('family','selection.json'),('ordinary','ordinary-selection.json')]:
        c=controllers[arm];n=0
        for i in indices:
            e=env(src[i]);old=bytes.fromhex(ref[i]['trips'][arm+'-'+f['preset']]['actions']);j=0
            while e.status==Status.RUNNING:
                a=int(c.scores(e.view).argmax());assert a==old[j];e.step(MOVES[a]);j+=1
            assert len(old)==j;n+=j
        counts[arm]=n
    runtime=set(f['runtime'])|{'freeze.json','selection.json','ordinary-selection.json'};out={}
    for key,module in list(sys.modules.items()):
        if key in harness_modules:continue
        path=getattr(module,'__file__',None)
        if path:
            p=Path(path)
            if p.suffix=='.py' and p.is_absolute() and (p.is_relative_to(ROOT/'results/RL90-2steps') or p.is_relative_to(ROOT/'maze') or (p.parent==HERE and p.name in runtime)):seen.add(p)
    for p in list(seen):
        if p.parent==HERE and p.name not in runtime:continue
        if p.is_file():out[('local/'+p.name) if p.parent==HERE else ('diplom/'+p.relative_to(ROOT).as_posix())]=digest(p)
    save(HERE/'runtime-trace.json',dict(indices=indices,actions=counts,used=out));print('runtime paths',len(out),'actions',counts,flush=True)
if __name__=='__main__':main()
