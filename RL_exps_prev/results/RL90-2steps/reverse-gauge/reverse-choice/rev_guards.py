"""Physical guard checks at previously sampled fit forks, including deliberately blocked attempts."""
from collections import Counter
import json
from rev_banks import HERE,FRESH,rows,put
import rev_policy as P
from contact_data import level,clone
from maze.grid import destination
from maze.environment import Environment,Status
def main():
    counts=Counter();examples=[];directions=set()
    for j in (0,1):
        for i,row in enumerate(rows(FRESH/f'train-{j:03}.jsonl')):
            record=json.loads((HERE/'branches'/f'fit-{j:03}-{i:03}.json').read_bytes());points={z['step']:z for z in record['states']}
            e=Environment(level(row),health_period=2);previous=(None,None);prior_pos=None
            assert P.event(e.view,previous) is None
            for t,a in enumerate(bytes.fromhex(record['baseline'])):
                if t>max(points,default=-1):break
                v=e.view
                if t in points:
                    z=points[t];kind,back=P.event(v,previous);assert kind==z['kind']
                    check=clone(e);check.step(P.MOVES[back]);assert check.moved and check.position==prior_pos and (check.view.fuel_distance,check.view.repair_distance)==previous
                    directions.add(P.MOVES.index(v.last_move));counts['positive_real_inverse']+=1
                    # Keep the same genuine preceding observation and attempt a physically blocked move.
                    blocked=next((m for m in P.MOVES if destination(v.window,(1,1),m) is None),None)
                    if blocked is not None:
                        q=clone(e);q.step(blocked);current=(v.fuel_distance,v.repair_distance)
                        assert q.moved is False and q.last_move==blocked and q.position==v.position and (q.view.fuel_distance,q.view.repair_distance)==current
                        assert P.event(q.view,current) is None;counts['blocked_rejected']+=1
                        if len(examples)<20:examples.append(dict(geometry=row['geometry'],step=t,position=v.position,positive_inverse=back,blocked=P.MOVES.index(blocked),readings=current,terminal_after_block=q.status.name))
                previous=(v.fuel_distance,v.repair_distance);prior_pos=e.position;e.step(P.MOVES[a])
    assert len(directions)==8 and counts['blocked_rejected']>100
    put(HERE/'guard-physics.json',dict(counts=counts,executed_directions=sorted(directions),examples=examples,purpose='Only at existing training forks, verify the inverse of a genuine movement and reject a real blocked attempt using its real previous readings. No resulting label or guard example is used for training or selection.'))
if __name__=='__main__':main()
