"""Full native dynamics, shared only while the executed moves of the five controllers agree."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,time,sys
from priority_banks import HERE,ES,panel,put,sha
sys.path.insert(0,str(ES))
from es_drive import Board,Environment,Status,clone,level,end,verify
import priority_policy as P
def finish_path(board,actions,proposed,terminal,indices):
    verify(board,actions,terminal);counts=Counter();sites=set();examples=[];state=board.origin();served=False;first={}
    for t,(a,w,f,c) in enumerate(zip(actions,proposed[::3],proposed[1::3],proposed[2::3],strict=True)):
        choices=P.decisions(w,f,c);assert all(choices[i]==a for i in indices)
        flag=('neither' if f==w and c==w else 'C-only' if f==w else 'F-only' if c==w else 'joint-agreement' if c==f else 'conflict')
        counts[flag]+=1
        if flag!='neither':
            counts[('after' if served else 'before')+'-service/'+flag]+=1;first.setdefault(flag,t)
        if flag=='conflict':
            tag=(state[0],w,f,c);sites.add(state[0])
            if len(examples)<12:examples.append([t,*board.pos(state[0]),state[1],state[2],w,f,c,a])
        state,service,_=board.go(state,a);served|=service is not None
    return dict(actions=actions.hex(),proposals=proposed.hex(),terminal=terminal,counts=counts,conflict_cells=len(sites),first=first,conflict_examples=examples)
def drive(row):
    root=Environment(level(row),health_period=2);stack=[(root,(None,None),list(range(5)),bytearray(),bytearray())]
    result={};paths=[];board=Board(row);steps=groups_n=cycle=0;P.proposals.cache_clear()
    while stack:
        e,h,indices,actions,proposal=stack.pop();seen={}
        while e.status is Status.RUNNING:
            v=e.view;k=(v,h,e.steps%2)
            if k in seen:
                start,ff,rr=seen[k];length=e.steps-start;repeats=(e.limit-e.steps-1)//length
                if repeats:
                    actions.extend(bytes(actions[start:])*repeats);proposal.extend(bytes(proposal[3*start:])*repeats)
                    e.steps+=repeats*length;e.refuels+=repeats*(e.refuels-ff);e.repairs+=repeats*(e.repairs-rr);cycle+=repeats*length
            else:seen[k]=(e.steps,e.refuels,e.repairs)
            triple=P.proposals(v,h);all_actions=P.decisions(*triple);groups_n+=1
            proposal.extend(triple);groups=defaultdict(list)
            for i in indices:groups[all_actions[i]].append(i)
            h=(v.fuel_distance,v.repair_distance);branches=list(groups.items());a,indices=branches.pop()
            if branches:seen={}
            for b,others in branches:
                child=clone(e);child.step(P.MOVES[b]);steps+=1;stack.append((child,h,others,actions+bytes([b]),proposal.copy()))
            actions.append(a);e.step(P.MOVES[a]);steps+=1
        idx=len(paths);paths.append(finish_path(board,actions,proposal,end(e),indices))
        for i in indices:result[P.METHODS[i]]=idx
    assert set(result)==set(P.METHODS)
    return dict(geometry=row.get('geometry'),tier=row.get('tier','dev'),arms=result,paths=paths,physical_steps=steps,group_decisions=groups_n,cycle_group_steps=cycle,public_cache_misses=P.proposals.cache_info().misses)
def run(job):
    split,i,row=job;out=HERE/('trips-'+split);out.mkdir(exist_ok=True);p=out/f'{i:03}.json'
    if p.exists():return
    put(p,drive(row))
def required(stage):
    if stage=='smoke':return ['201','202']
    if stage=='primary':
        assert (HERE/'smoke-summary.json').is_file();return ['301','302']
    assert json.loads((HERE/'primary-summary.json').read_bytes())['qualifies']
    return ['311','312','313','314','dev']
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','primary','replicate']);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    lock=json.loads((HERE/'lock.json').read_bytes());assert all(sha(HERE/n)==h for n,h in lock['files'].items())
    with ProcessPoolExecutor(a.workers) as pool:
        for s in required(a.stage):
            t=time.monotonic();rr=panel(s);assert len(rr)==100
            if s!='dev':assert sha(HERE/f'bank-{s}.jsonl')==lock['banks'][s]
            for k,f in enumerate(as_completed([pool.submit(run,(s,i,r)) for i,r in enumerate(rr)]),1):
                f.result()
                if k%25==0:print(s,k,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()
