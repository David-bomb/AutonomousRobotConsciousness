"""H-06. Reconstruct issuance under 32 simultaneous SARSA rollouts from completion-only logs."""
from scope112 import *
import math,random,collections,itertools
def reads(p):return [json.loads(l) for l in p.read_bytes().splitlines()]
def physical(m,t):
    r=m[t['name']];g=r['grid']
    y=next(y for y,row in enumerate(g) if 'A' in row);x=g[y].index('A');f,h=r['fuel'],r['health']
    def floor(x,y):return 0<=x<len(g[0]) and 0<=y<len(g) and g[y][x]!='#'
    def advance(a):
        nonlocal x,y
        dx,dy=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))[a]
        moved=floor(x+dx,y+dy) and floor(x+dx,y) and floor(x,y+dy)
        if moved:x+=dx;y+=dy
        return g[y][x] if moved else '.',not moved
    require(r['shortest']==t['shortest']==1,'one step')
    collision=0;services='';visits=''
    for i,c in enumerate(t['commands'],1):
        cell,hit=advance(int(c));collision+=hit
        if cell in 'FR':
            visits+=cell
            if cell not in services:services+=cell
        f=100 if cell=='F' else f-1;h=100 if cell=='R' else h-int(i%2==0)
        code='SUCCESS' if cell=='B' else 'EMPTY' if not f else 'BROKEN' if not h else 'LIMIT' if i>=500 else ''
        require(bool(code)==(i==t['steps']),(t['name'],i,t['steps'],code))
    v=(i-1)/2; ln=math.log(2)
    fraction=math.log(1+v) if v<=1 else ln+(v-1)/2 if v<=3 else ln+1+math.expm1(min(v-3,3))/2
    cost=.15*fraction/(ln+1+math.expm1(3)/2)
    require(code==t['status'] and t['bumps']==collision and services==t['services'] and visits.count('F')==t['refuels'] and visits.count('R')==t['repairs'],(code,collision,services,visits,t))
    require(abs((1-cost if code=='SUCCESS' else 0)-t['actual_return'])<1e-12,'return')
def eps(rng,offset,n):
    r=copy_rng(rng)
    return [str(r.randrange(8)) if r.random()<.5+(.1-.5)*min(1,(offset+i)/131072) else '' for i in range(n)]
def copy_rng(rng):
    r=random.Random(0);r.setstate(rng.getstate());return r
def resolve(a,base,rand,cap=200000):
    # Throughout ticks 1..32 the deck replaces all finishers. Afterwards no replacements.
    out=[];calls=0;ids=[];ends=[];starts=[1]*32
    def visit(used):
        nonlocal calls
        calls+=1
        if calls>cap:raise ValueError(('too many candidates',len(ids)))
        i=len(ids)
        if i==len(starts):
            out.append((tuple(ids),tuple(ends),tuple(starts)))
            return
        if i>=len(a):return
        t=a[i];commands=t['commands']
        for d,start in enumerate(starts):
            if d in used or base[d]!=t['name']:continue
            end=start+len(commands)-1
            if ends and (end,d)<=(ends[-1],ids[-1]):continue
            ok=True
            for tick,c in enumerate(commands,start):
                # Deletions before this tick are known from the completion prefix.
                pos=32*(tick-1) if tick<=32 else len(starts)*(tick-1)-sum(tick-1-z for z in ends if z<tick)-sum(y-1 for y in starts)
                pos+=d-sum(j<d and z<tick for j,z in zip(ids,ends))
                if rand[pos] and c!=rand[pos]:ok=False;break
            if not ok:continue
            if end<32:starts.append(end+1)
            ids.append(d);ends.append(end);used.add(d)
            visit(used)
            used.remove(d);ids.pop();ends.pop()
            if end<32:starts.pop()
    visit(set())
    return out,calls
def ledger(rows,idx,w,offset,rand,deck_at,phase):
    ids,ends,starts=w
    ticks=collections.defaultdict(list)
    for i,(d,end) in enumerate(zip(ids,ends)):
        t=rows[idx+i]
        for j,c in enumerate(t['commands']):
            ticks[starts[d]+j].append((deck_at+d+1,i+idx+1,t['name'],j+1,c))
    output=[]
    for tick in sorted(ticks):
        for lane,(d,fin,n,j,c) in enumerate(sorted(ticks[tick]),1):
            u=len(output)
            require(not rand[u] or rand[u]==c,'exploration draw')
            output.append(dict(command=offset+u+1,phase=phase,draw=d,lane=lane,completion=fin,map=n,step=j,action=c,explore=bool(rand[u])))
    return output
def main():
    directory=X/'checks/ordering'/digest(Path(__file__))[:10]
    p=e(96)/'excess-v1/p1-n16/train.jsonl'
    gen=[next((X/'early'/arm/'S1').glob('gen-*/tape.bin')) for arm in ('A','B')]
    require(digest(gen[0])==digest(gen[1])==read(X/'early/sync/A/S1.json')['tape'],'paired')
    require(read(X/'early/sync/A/S1.json')==read(X/'early/sync/B/S1.json'),'state')
    m0=read(X/'archive-v1/manifest.json')['files']
    print('original',str(m0[name(p)])[:120],digest(p),flush=True)
    require(digest(p) in str(m0[name(p)]),'archive')
    m={r['name']:r for r in reads(e(96)/'train.jsonl') if r['tier']==1}
    contract=read(X/'early/A/S1/contract.json')
    names=contract['current']
    require(contract['seed']==95014 and len(names)==16 and set(names)<=m.keys(),'rows')
    old,new=map(reads,(p,gen[0]))
    for r in itertools.chain(old,new):physical(m,r)
    print('physical',len(old),len(new),flush=True)
    deck=random.Random(95014);pilot=random.Random(95003)
    base=[]
    for _ in range(900):base+=deck.sample(names,len(names))[::-1]
    result=dict(sha=[digest(p),digest(gen[0])],model_seed=95002,deck_seed=95014,model_rng=95003,lanes=32,wanted=1024,physical=[len(old),len(new)],first_completion=next(i+1 for i,(x,y) in enumerate(zip(old,new)) if x!=y),waves=[])
    offset=idx=0
    for phase in range(1,30):
        rand=eps(pilot,offset,16000)
        solutions=[]
        for a in [old,new]:
            out,calls=resolve(a[idx:],base[idx:],rand)
            print(phase,idx,len(out),calls,flush=True)
            require(out,'no solution')
            solutions.append(out)
        all_sides=[[ledger(a,idx,w,offset,rand,idx,phase) for w in ws] for a,ws in zip([old,new],solutions)]
        def prefix(x):return [(t['map'],t['draw'],t['step'],t['action']) for t in x]
        candidates=[[prefix(y) for y in ys] for ys in all_sides]
        result['waves'].append(dict(wave=phase,first_draw=idx+1,commands=[sorted(set(map(len,rows))) for rows in candidates],solutions=list(map(len,candidates))))
        if all(r==candidates[0][0] for side in candidates for r in side):
            n=len(candidates[0][0]);k=len(solutions[0][0][0])
            require(all(old[idx+i]==new[idx+i] for i in range(k)),'hidden change')
            for j in range(n):
                if rand[j]:pilot.random();pilot.randrange(8)
                else:pilot.random()
            pilot.shuffle(list(range(n)));offset+=n;idx+=k
        else:
            at=[next((i for i,(u,v) in enumerate(zip(l,r)) if u!=v),min(len(l),len(r))) for l,r in itertools.product(*candidates)]
            result.update(certain_complete_draws=idx,certain_prefix=offset+min(at),first_difference_interval=[offset+min(at)+1,offset+max(at)+1],examples=[[y[min(at)] for y in ys[:2]] for ys in all_sides])
            save(directory/'diverging-wave.json',all_sides)
            break
    print('first',str(result.get('examples'))[:700])
    save(directory/'report.json',result)
if __name__=='__main__':main()
