"""Check depth monotonicity, eight-action certificates and exact comparison to ordinary one-step voting."""
from collections import Counter
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from paired_exploration import cases
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from observable_lookahead import fixed,sample


def twin_trials():
    results=json.loads((SURVEY/"paired-exploration-audit.json").read_bytes())["results"]
    by_name={r["pair"]:r for r in results}
    measured=[];bounds=Counter()
    for name,rows,history in cases():
        boards=[Board(r) for r in rows];trip=Trip(boards[0]);ref=by_name[name]
        prefix_set={int(k) for k in ref["measured"]}
        for t in range(len(history)+1):
            if t in prefix_set:
                s=ref["measured"][str(t)];v=fixed(boards,trip.p,trip.f,trip.h,trip.n%2)
                known=s["trace"] is not None
                if known:
                    probe=bytes.fromhex(s["trace"]["probe"])
                    if probe:assert np.all(v[:,probe[0]]==2)
                    assert np.all(v.max(axis=1)==2)
                else:
                    for depth,score in zip((1,4,8),v.max(axis=1)):
                        bounds[f"impossible_by_depth_{depth}"]+=int(score<2)
                bounds["solvable" if known else "impossible"]+=1
                measured.append(dict(pair=name,t=t,solvable=known,v=v.tolist()))
            if t<len(history):trip.step(history[t])
    return measured,bounds


def states():
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    data=json.loads((SURVEY/"capacity-worlds-audit.json").read_bytes())["records"]
    groups={};rows=[]
    for rec in data:
        index,t,tag=rec["index"],rec["step"],rec["tag"]
        board=Board(json.loads(raw[index]));trip=Trip(board)
        moves=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{index:05}.json").read_bytes())["base"]["actions"])
        prev=trip.p;pf=pr=-1
        for a in moves[:t]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot();prev=trip.p;trip.step(a)
        _,_,_,fuel,hp,fd,rd,_,_=trip.snapshot();legal=np.asarray(board.table[trip.p])!=trip.p
        values,stats=sample(bytes(trip.memory),board.width,board.height,trip.p,prev,board.goal,fd,rd,pf,pr,fuel,hp)
        assert list(stats)==rec["counts"]
        baseline=np.asarray(rec["votes"][0]);assert np.array_equal(values[0,legal],baseline[1:][legal])
        own=moves[t];truth=rec["actual"];chosen=[]
        for h,v in zip((1,4,8),values):
            best=int(np.where(legal,v,-1).argmax())
            a=best if legal[own] and baseline[0]>=2 and v[best]-v[own]>=.15*baseline[0] else own
            g=groups.setdefault(tag+"/"+str(h),Counter())
            g.update(states=1,supported=int(baseline[0]>=2),changed=int(a!=own),
                     rescued=int(truth[a] and not truth[own]),lost=int(truth[own] and not truth[a]),
                     scores_changed=int((v[legal]!=values[0,legal]).any()),
                     choice_differs=int(bool(chosen) and a!=chosen[0]))
            chosen.append(a)
        rows.append(dict(index=index,t=t,tag=tag,v=values.tolist(),chosen=chosen,own=own,alive=truth))
    return rows,groups


def main():
    measured,bounds=twin_trials();print(bounds,flush=True)
    data,groups=states()
    put(SURVEY/"observable-lookahead-audit.json",encode(dict(implementation=digest(SURVEY/"observable_lookahead.dll"),
        plan=digest(HERE/"observable-lookahead-plan.json"),twins=measured,certificates=bounds,training=data,groups=groups)))
    print(groups,flush=True)


if __name__=="__main__":main()
