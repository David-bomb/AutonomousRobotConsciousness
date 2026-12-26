"""Native full-trip tree, with lossless action tapes and an independent final-state replay."""
from collections import defaultdict
from hashlib import sha256
import json,time
from es_banks import HERE,REV,panel,put
from rev_data import Board,Environment,Status,clone,level,end,verify,clear
import es_policy as P
import numpy as np
def reset():
    clear();P.features.cache_clear();P.routes.cache_clear();P.baseline.cache_clear()
def drive(row,configs):
    names=list(configs);theta=np.asarray(list(configs.values()),dtype=np.float64)
    zero=~np.any(theta,axis=1);board=Board(row)
    root=Environment(level(row),health_period=2);stack=[(root,(None,None),list(range(len(names))),bytearray(),bytearray())]
    result={};paths=[];step_calls=0;group_calls=0;cycle_moves=0
    while stack:
        env,pair,idx,actions,old_actions=stack.pop();seen={}
        while env.status is Status.RUNNING:
            view=env.view;key=(view,pair,env.steps%2)
            if key in seen:
                t,ff,rr=seen[key];length=env.steps-t;repeats=(env.limit-env.steps-1)//length
                if repeats:
                    actions.extend(bytes(actions[t:])*repeats);old_actions.extend(bytes(old_actions[t:])*repeats)
                    env.steps+=repeats*length;env.refuels+=repeats*(env.refuels-ff);env.repairs+=repeats*(env.repairs-rr);cycle_moves+=repeats*length
            else:seen[key]=(env.steps,env.refuels,env.repairs)
            q,phi=P.features(view,pair);old=int(q.argmax());group_calls+=1
            if phi is None:groups={old:idx}
            else:
                proposed=P.batch(q,phi,theta[idx]).argmax(axis=1);groups=defaultdict(list)
                for arm,a in zip(idx,proposed.tolist()):groups[old if zero[arm] else a].append(arm)
            pair=(view.fuel_distance,view.repair_distance);old_actions.append(old);branches=list(groups.items());a,idx=branches.pop()
            if branches:seen={}
            for b,other in branches:
                copied=clone(env);copied.step(P.MOVES[b]);step_calls+=1;stack.append((copied,pair,other,actions+bytes([b]),old_actions.copy()))
            actions.append(a);env.step(P.MOVES[a]);step_calls+=1
        terminal=end(env);verify(board,actions,terminal);path=len(paths)
        state=board.origin();edits=0;cells=set();first=None;last=None;after=0;visited=False
        for t,(a,b) in enumerate(zip(actions,old_actions)):
            if a!=b:
                edits+=1;cells.add(state[0]);first=t if first is None else first;last=t;after+=visited
            state,service,_=board.go(state,a);visited|=service in ('F','R')
        paths.append(dict(actions=actions.hex(),w9_actions_on_path=old_actions.hex(),terminal=terminal,edits=edits,distinct_edited_cells=len(cells),first_edit=first,last_edit=last,edits_after_service=after))
        for i in idx:result[names[i]]=path
    assert set(result)==set(names)
    return dict(geometry=row['geometry'],tier=row['tier'],arms=result,paths=paths,counts=dict(unique_score_states=P.baseline.cache_info().misses,group_score_requests=group_calls,physical_step_calls=step_calls,cycle_group_steps=cycle_moves,logical_episodes=len(names),logical_moves=sum(paths[result[n]]['terminal'][5] for n in names),unique_parameter_vectors=len(set(map(tuple,theta.tolist())))))
def run_one(args):
    split,index,row,configs=args;folder=HERE/split;folder.mkdir(exist_ok=True);store=folder/f'{index:03}.json'
    digest=sha256(json.dumps(configs,separators=(',',':')).encode()).hexdigest()
    if store.exists():
        d=json.loads(store.read_bytes());assert d['geometry']==row['geometry'] and d['configs_sha256']==digest;return index
    reset();out=drive(row,configs);out['configs_sha256']=digest;put(store,out);reset();return index
def check():
    original=P.first_combined.load((P.BASE/'selection.json').read_bytes())
    checks=[]
    for row in [next(r for r in panel('pilot') if r['tier']==t) for t in ['H1','H2','H3','H4']]:
        e=Environment(level(row),health_period=2);native=P.load(b'{"theta":[0,0,0,0,0,0,0,0]}');trace=bytearray();reset();nroute=0
        while e.status is Status.RUNNING:
            v=e.view;q=original.scores(v);z=native.scores(v);assert q.dtype==z.dtype and q.shape==z.shape and q.tobytes()==z.tobytes()
            if e.steps<3:
                x,y=v.position;g=(x+v.dx,y+v.dy);assert np.array_equal(P.routes(v.memory,g),P.fallback(v.memory,g));nroute+=1
            a=int(z.argmax());trace.append(a);e.step(P.MOVES[a])
        verify(Board(row),trace,end(e));out=drive(row,{'W9':[0.]*8})
        assert out['paths'][0]['actions']==trace.hex() and out['paths'][0]['terminal']==end(e)
        checks.append(dict(geometry=row['geometry'],moves=len(trace),all_numeric_bytes_identical=True,native_vs_python_route_grids=nroute))
    put(HERE/'preflight.json',dict(checks=checks,physical_engine='stock Environment.step and independent Board.go'))
if __name__=='__main__':check()
