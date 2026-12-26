"""Независимое воспроизведение ресурсов, сервисов, памяти и результата из записанных ходов."""
from pathlib import Path
from hashlib import sha256
import json,os,sys
import numpy as np
HERE=Path(__file__).resolve().parent
DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
if not (DIP/'maze/interface.py').exists(): DIP=next(p for p in HERE.parents if (p/'maze/interface.py').exists())
DIR=[(0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)]

def replay(row,actions,expected_collision=None):
    grid=row['grid'];w,h=len(grid[0]),len(grid);fuel,health=row['fuel'],row['health'];f=r=0;out='RUNNING';handoff=None
    x,y=next((x,y) for y,s in enumerate(grid) for x,c in enumerate(s) if c=='A');sites=[(x,y,c) for y,s in enumerate(grid) for x,c in enumerate(s) if c in 'FR'];known={(x,y) for x,y,c in sites};
    def visit(i):
        nonlocal handoff
        known.update((xx,yy) for xx in range(x-1,x+2) for yy in range(y-1,y+2) if 0<=xx<w and 0<=yy<h)
        if handoff is None:
            kinds={k for a,b,k in sites if all((u,v) in known for u in range(a-1,a+2) for v in range(b-1,b+2))}
            if len(kinds)==2:handoff=i
    visit(0)
    for i,a in enumerate(actions,1):
        assert out=='RUNNING';dx,dy=DIR[int(a)];X,Y=x+dx,y+dy
        moved=0<=X<w and 0<=Y<h and grid[Y][X]!='#' and grid[Y][x]!='#' and grid[y][X]!='#'
        assert moved==(i!=expected_collision),(row['name'],i,a,(x,y),expected_collision)
        if moved:x,y=X,Y
        fuel-=1;health-=int(i%2==0);c=grid[y][x] if moved else None
        if c=='F':f+=1;fuel=100
        elif c=='R':r+=1;health=100
        out='SUCCESS' if c=='B' else 'EMPTY' if fuel==0 else 'BROKEN' if health==0 else 'LIMIT' if i>=8*w*h else 'RUNNING'
        visit(i)
    return out,handoff,f,r,fuel,health,[x,y]

def main():
    bank={}
    for file in ('E-0016/data/train.jsonl','E-0016/sequence/train.jsonl','E-0016/data/dev.jsonl'):
        for text in (DIP/'results'/file).read_bytes().splitlines():
            r=json.loads(text);bank[r['name']]=r
    counts={}
    output=HERE/'replay-audit.json'
    if output.exists():
        counts=json.loads(output.read_bytes())
    for stage in sys.argv[1:]:
        total=0;moves=0;collisions=0
        if stage in ('causal1','causal_all'):
            for p in (HERE/stage).glob('*.npz'):
                with np.load(p) as a:
                    row=bank[str(a['name'])];assert str(a['geometry'])==row['geometry'];trace=str(a['trace']);state=replay(row,trace);total+=1;moves+=len(trace)
                    assert state[0]==str(a['outcome']) and (state[1] is not None)==bool(a['complete'])
                    if 'meta' in a:
                        for meta,backs,rewards,legal in zip(a['meta'],json.loads(str(a['actions'])),a['rewards'],a['legal'],strict=True):
                            for b in backs:
                                invalid=not legal[int(b[0])];collisions+=int(invalid)
                                actions=trace[:int(meta[0])]+b;s=replay(row,actions,int(meta[0])+1 if invalid else None);total+=1;moves+=len(actions)
                                assert list(rewards[int(b[0])])==[int(s[0]=='SUCCESS' or s[1] is not None),int(s[2]>0),int(s[3]>0),min(200,s[4]+s[5])]
        elif stage in ('samples1','samples2'):
            for p in (HERE/stage).glob('*.npz'):
                with np.load(p) as a:
                    row=bank[str(a['name'])];assert str(a['geometry'])==row['geometry']
                    actions=a['actions'];s=replay(row,actions);total+=1;moves+=len(actions)
                    assert s[0]==str(a['outcome']) and bool(a['complete'])==(s[1] is not None)
        else:
            for p in (HERE/stage).glob('*.json'):
                if p.name in ('bank.json','summary.json'):continue
                item=json.loads(p.read_bytes());row=bank[item['name']];assert item['geometry']==row['geometry']
                if 'trips' not in item:
                    if 'actions' in item and 'outcome' in item:
                        seq=item['actions'];s=replay(row,seq);total+=1;moves+=len(seq)
                        assert item['outcome']==s[0] and item['refuels']==s[2] and item['repairs']==s[3]
                        assert item['final']==list(s[4:6]) and item['position']==s[6]
                    continue
                for t in item['trips']:
                    seq=t['actions'];s=replay(row,seq);total+=1;moves+=len(seq)
                    assert t['status']==s[0] and t['both']==bool(s[2] and s[3])
                    if 'switch' in t:
                        # The handoff is consulted at the beginning of a running step.
                        expected=s[1] if s[1]!=len(seq) or s[0]=='RUNNING' else None
                        assert t['switch']==expected,(item['name'],t['switch'],expected)
                    if 'stock' in t:assert t['stock']==list(s[4:6]) and t['position']==s[6]
        info={'trajectories':total,'actions_replayed':moves,'counterfactual_wall_attempts':collisions}
        register=HERE/stage/'bank.json'
        if register.exists():info['register_sha256']=sha256(register.read_bytes()).hexdigest()
        if stage in counts:assert counts[stage]==info
        counts[stage]=info;print(stage,info,flush=True)
    output.write_text(json.dumps(counts,indent=2),encoding='utf8')
if __name__=='__main__':main()
