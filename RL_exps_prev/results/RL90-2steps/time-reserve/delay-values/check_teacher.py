"""Parity and boundary checks with independent simulator, shortest-path solver and real witnesses."""
from importlib import import_module
from unittest.mock import patch
import numpy as np
from banks_delay import HERE,DELAYS,lines,save
from native_delay import inputs,samples,oracle,INF
from physical_delay import env,clone,MOVES,Status
Teacher=import_module('results.RL-2steps.shared.teacher').Teacher
def main():
    rows=lines(HERE/'fresh/valid-000.jsonl')[:50];checks=0;positions=0;positive=0;negative=0;witness=[];enc=0;examples=[];brutal=[]
    for ix,r in enumerate(rows):
        e=env(r);t=Teacher(e.level);previous=(None,None);off=ix%5
        # Ground the native physical sampler in a canonical complete successful trip.
        aa=[];states=[]
        while e.status==Status.RUNNING:
            scores=t.scores(e);a=int(scores.argmin());assert scores[a]<INF
            states.append((e.view,previous));aa.append(a)
            previous=(e.view.fuel_distance,e.view.repair_distance);e.step(MOVES[a])
        assert e.status==Status.SUCCESS
        xs,ys,ms=samples(r,319+ix,bytes(aa),-1,84)
        for x,m in zip(xs,ms):
            v,h=states[m[0]];z,pm=inputs(v,h);assert np.array_equal(z,x),(ix,m[0],np.flatnonzero(z!=x)[:20]);enc+=1
        e=env(r)
        for a in aa:
            if e.steps%13==off or e.steps==len(aa)-1 or (e.position in t.sites and e.steps%3==0):
                original=e.limit
                for lim in ([original,e.steps+1] if e.steps%3==0 else [original]):
                    e.limit=lim;ref=oracle(r,e)
                    for j,k in enumerate(DELAYS):
                        c=clone(e)
                        # A blocked command consumes a physical tick without service, even at F or R.
                        with patch('maze.environment.destination',return_value=None):
                            for _ in range(k):
                                if c.status!=Status.RUNNING:break
                                c.step(MOVES[0])
                        expected=t.scores(c) if c.status==Status.RUNNING else np.full(8,INF)
                        expected=np.minimum(INF,expected.astype(np.int64)+k)
                        assert np.array_equal(expected,ref[:,j]),(ix,e.steps,k,lim,expected,ref[:,j])
                        checks+=8;positive+=int((expected<INF).sum());negative+=int((expected>=INF).sum())
                        if len(witness)<50 and j==ix%11 and c.status==Status.RUNNING and np.min(expected)<INF:
                            a0=int(expected.argmin());route=[a0];c.step(MOVES[a0])
                            while c.status==Status.RUNNING:
                                a1=int(t.scores(c).argmin());route.append(a1);c.step(MOVES[a1])
                            assert c.status==Status.SUCCESS and k+len(route)==expected[a0]
                            witness.append(dict(geometry=r['geometry'],step=e.steps,delay=k,route=bytes(route).hex(),length=len(route),phase=e.steps%2))
                        if len(examples)<45 and (ref[:,j]<INF).any() and (ref[:,j]>=INF).any() and k>0:examples.append(dict(geometry=r['geometry'],step=e.steps,delay=k,all_costs=ref[:,j].tolist()))
                    positions+=1
                e.limit=original
            e.step(MOVES[a])
        if ix%10==0:print(ix,checks,enc,flush=True)
    save(HERE/'oracle-audit.json',dict(action_delay_checks=checks,tested_positions_and_limits=positions,positive=positive,negative=negative,byte_equal_public_encodings=enc,geometries=len(rows),physical_positive_witnesses=witness,examples=examples,agreement=True,future_path='legal moves only; parity-aware shortest first contacts; no future intentional hitting of walls'))
if __name__=='__main__':main()
