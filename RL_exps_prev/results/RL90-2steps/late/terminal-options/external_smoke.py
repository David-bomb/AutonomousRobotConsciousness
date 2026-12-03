"""Load the exported candidate by its standard entry and independently check three physical runs."""
from hashlib import sha256
from importlib import util
import json
from banks import HERE,ROOT,SUITE

def main():
    dest=SUITE/'late/terminal-options';seal=json.loads((dest/'seal.json').read_bytes());
    for n,h in seal['files'].items():assert sha256((dest/n).read_bytes()).hexdigest()==h,n
    spec=util.spec_from_file_location('_exported_terminal_entry',dest/(seal['entry']+'.py'));mod=util.module_from_spec(spec);spec.loader.exec_module(mod);controller=mod.load((dest/seal['weights']).read_bytes())
    from maze.environment import Environment,Status
    from maze.interface import Move
    from maze.levels import Level
    rows=list(map(json.loads,(dest/'first-train.jsonl').read_bytes().splitlines()));expected=list(map(json.loads,(dest/'smoke.jsonl').read_bytes().splitlines()));moves=tuple(Move)
    edited=[];held=list(map(json.loads,(dest/'held-first.jsonl').read_bytes().splitlines()));candidate=json.loads((dest/'freeze.json').read_bytes())['policy']
    for i,row in enumerate(held):
        if row['runs'][candidate]['edits']:edited.append(i)
    ids=list(dict.fromkeys((edited+[0,37,72])))[:3]
    for i in ids:
        r=rows[i];e=Environment(Level.parse('\n'.join([r['name'],f"{r['fuel']} {r['health']}",*r['grid']])),health_period=2);seq=bytearray()
        while e.status is Status.RUNNING:
            a=int(controller.scores(e.view).argmax());seq.append(a);e.step(moves[a])
        assert expected[i]['actions']==seq.hex() and expected[i]['outcome']==e.status.name
    print(json.dumps(dict(checked=ids,closure_files=len(seal['files']),all_equal=True)),flush=True)

if __name__=='__main__':main()
