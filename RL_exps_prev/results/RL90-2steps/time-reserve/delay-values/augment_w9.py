"""Capture new on-policy training starts with exact last-viable decisions and matched successes."""
import argparse,json,os
from banks_delay import HERE,lines
from physical_delay import env,base,MOVES,Status
from native_delay import oracle,INF
def run(r):
    e=env(r);h=(None,None);aa=bytearray();first=None;first_event=None;last_viable=True
    while e.status==Status.RUNNING:
        v=e.view;q=base(v,h);a=int(q.argmax())
        if first is None:
            dx=oracle(r,e)[:,0];ok=dx<INF
            if ok.any() and not ok[a]:
                first=e.steps;first_event=dict(step=e.steps,position=e.position,fuel=e.fuel,health=e.health,F=v.fuel_distance,R=v.repair_distance,viable=ok.tolist(),parent=a,refuels=e.refuels,repairs=e.repairs)
        aa.append(a);h=v.fuel_distance,v.repair_distance;e.step(MOVES[a])
    return dict(geometry=r['geometry'],tier=r['tier'],family=r['family'],outcome=e.status.name,actions=aa.hex(),first=first,first_event=first_event,refuels=e.refuels,repairs=e.repairs)
def main():
    p=argparse.ArgumentParser();p.add_argument('offset',type=int);p.add_argument('stride',type=int);p.add_argument('--shards',type=int,default=16);a=p.parse_args();out=HERE/'onpolicy';out.mkdir(exist_ok=True)
    # Interleave tiers to leave matched early evidence even if acquisition is interrupted.
    indices=[u+25*t for u in range(25) for t in range(4)]
    for j in range(a.shards):
        rr=lines(HERE/'fresh'/f'train-{j:03}.jsonl')
        for k in range(a.offset,100,a.stride):
            i=indices[k];dest=out/f'{j:03}-{i:03}.json'
            if dest.exists():continue
            payload=run(rr[i]);tmp=dest.with_suffix('.partial');tmp.write_text(json.dumps(payload,separators=(',',':')));os.replace(tmp,dest)
        print('on-policy shard',j,'lane',a.offset,flush=True)
if __name__=='__main__':main()
