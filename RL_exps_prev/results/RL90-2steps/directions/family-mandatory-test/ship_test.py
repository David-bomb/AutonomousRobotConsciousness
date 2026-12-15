"""Mirror the complete experiment and exercise both inherited neural heads from its canonical path."""
import argparse,hashlib,importlib.util,json,shutil,sys
from pathlib import Path
from register_test import HERE,DIP,SUITE,digest,lines,save
DST=SUITE/'directions/family-mandatory-test'
def manifest():
    excluded={'delivery.json','export-check.json','submitted.json'};fs=[p for p in HERE.iterdir() if p.is_file() and p.suffix in {'.py','.json','.jsonl','.md','.txt'} and p.name not in excluded];save(HERE/'delivery.json',dict(destination=str(DST),n=len(fs),bytes=sum(p.stat().st_size for p in fs),files={p.name:digest(p) for p in sorted(fs)}))
def copy_export():
    m=json.loads((HERE/'delivery.json').read_bytes());DST.mkdir(exist_ok=True,parents=True);files={**m['files'],'delivery.json':digest(HERE/'delivery.json')}
    for n,h in files.items():
        assert Path(n).name==n and digest(HERE/n)==h
        if not(DST/n).exists() or digest(DST/n)!=h:shutil.copy2(HERE/n,DST/n)
        assert digest(DST/n)==h
    for sel in ('seal.json','ordinary-seal.json','proof-seal.json'):
        for rel,h in json.loads((DST/sel).read_bytes())['files'].items():assert digest(DST/rel)==h,(sel,rel)
    save(HERE/'export-check.json',dict(destination=str(DST),verified=len(files),manifest=files['delivery.json'],size=sum((DST/n).stat().st_size for n in files),verified_inherited_dependencies=True));shutil.copy2(HERE/'export-check.json',DST/'export-check.json')
def cold():
    sys.path.insert(0,str(DIP));from maze.environment import Environment,Status
    from maze.levels import Level
    from maze.interface import Move
    moves=tuple(Move);s=importlib.util.spec_from_file_location('_external_mandatory_entry',DST/'entry_test.py');mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod);res=json.loads((DST/'results.json').read_bytes());f=json.loads((DST/'freeze.json').read_bytes());counts={n:0 for n in ('family','ordinary','proof')};witnesses={}
    controllers={n:mod.load((DST/('selection.json' if n=='family' else n+'-selection.json')).read_bytes()) for n in counts}
    for bank in ('first','second'):
        picks=sorted(set([0,33,66,99]+[i for n in ('family','ordinary') for fld in ('wins','losses') for i in res['banks'][bank][n][fld][:2]]));witnesses[bank]=picks;maps=lines(DST/(bank+'-maps.jsonl'));routes=lines(DST/(bank+'-routes.jsonl'))
        for i in picks:
            r=maps[i];level=Level.parse('\n'.join([r['name'],f'{r["fuel"]} {r["health"]}',*r['grid']]));ee={n:Environment(level,health_period=2) for n in counts};expected={n:bytes.fromhex(routes[i]['trips']['proof' if n=='proof' else n+'-'+f['preset']]['actions']) for n in counts}
            while any(e.status==Status.RUNNING for e in ee.values()):
                for n,e in ee.items():
                    if e.status==Status.RUNNING:
                        j=int(controllers[n].scores(e.view).argmax());assert j==expected[n][e.steps];e.step(moves[j]);counts[n]+=1
            assert all(e.steps==len(expected[n]) for n,e in ee.items())
    save(HERE/'cold-check.json',dict(loaded=str(DST/'entry_test.py'),indices=witnesses,actions=counts,seal=digest(DST/'seal.json')));print('cold verified',counts,flush=True)
def main():
    manifest();copy_export();cold();manifest();copy_export();print('final archive',json.loads((HERE/'export-check.json').read_bytes()),flush=True)
if __name__=='__main__':main()
