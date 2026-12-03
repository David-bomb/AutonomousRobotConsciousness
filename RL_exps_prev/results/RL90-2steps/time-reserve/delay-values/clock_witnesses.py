"""Locate the first decision affected by the exact hidden deadline in each discordant full route."""
import json
from copy import copy
from banks_delay import HERE,lines,save
from physical_delay import env,MOVES
from native_delay import oracle,INF
def main():
    rows=lines(HERE/'development-a-maps.jsonl');out=[]
    for i,r in enumerate(rows):
        one=json.loads((HERE/'runs-oracle-development-a'/f'{i:03}.json').read_bytes())['trips'];other=json.loads((HERE/'runs-oracle-clock-development-a'/f'{i:03}.json').read_bytes())['trips']
        for tag in ('zero','margin'):
            a=one['oracle-'+tag];b=other['clockless-'+tag]
            if (a['outcome']=='SUCCESS')==(b['outcome']=='SUCCESS'):continue
            aa=bytes.fromhex(a['actions']);bb=bytes.fromhex(b['actions']);j=next(k for k,(x,y) in enumerate(zip(aa,bb)) if x!=y);e=env(r)
            for act in aa[:j]:e.step(MOVES[act])
            wide=copy(e);wide.limit=10**7;finite=oracle(r,e);inf=oracle(r,wide)
            out.append(dict(index=i,geometry=r['geometry'],tier=r['tier'],mode=tag,first_changed_step=j,steps_remaining=e.limit-e.steps,position=e.position,refuels=e.refuels,repairs=e.repairs,fuel=e.fuel,health=e.health,F=e.view.fuel_distance,R=e.view.repair_distance,actual_with_clock=aa[j],actual_without_clock=bb[j],real_termination_with_clock=a['outcome'],real_termination_without_clock=b['outcome'],lengths=[len(aa),len(bb)],costs_with_clock=finite.tolist(),costs_without_clock=inf.tolist()))
    save(HERE/'clock-counterexamples.json',dict(rows=out,count=len(out)))
if __name__=='__main__':main()
