"""Compare the independent true-grid runner with the canonical maze Environment after every witness command."""
from collections import Counter
from base import *
from proof import Physical
sys.path.insert(0,str(DIP))
from maze.environment import Environment
from maze.levels import Level
from maze.interface import Move
def main():
    counts=Counter();mm=tuple(Move)
    for index,line in enumerate((P/'train-1600.jsonl').read_bytes().splitlines()):
        r=json.loads(line);level=Level.parse('\n'.join([r['name'],f"{r['fuel']} {r['health']}",*r['grid']]))
        for wit in read(P/'witnesses'/f'{index:04}.json')['constructed']:
            a=Physical(r);e=Environment(level);aa=bytes.fromhex(wit['actions'])
            for k in aa:
                moved=a.move(k);v=e.step(mm[k])
                assert e.moved==moved and a.state==e.status.name and a.p==v.position[0]+a.w*v.position[1] and (a.f,a.hp,a.t)==(v.fuel,v.health,e.steps)
                assert bytes(a.memory)==''.join(v.memory).encode();counts['commands']+=1;counts['diagonal']+=k>=4
            assert a.state==e.status.name=='SUCCESS';counts['witnesses']+=1
        counts['maps']+=1
    write(P/'canonical-proof.json',dict(counts=counts,environment=sha(DIP/'maze/environment.py'),grid=sha(DIP/'maze/grid.py'),memory=sha(DIP/'maze/memory.py')))
    print(counts,flush=True)
if __name__=='__main__':main()
