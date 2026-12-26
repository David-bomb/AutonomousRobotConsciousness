"""Physical diagnostic of one real H24 intervention, then pure W9 until terminal."""
import argparse,json
from collections import Counter
from core import HERE,MOVES,Status,decide,make_environment,save
from check_actual import replay
import analysis as A
def run(bank):
    maps=[json.loads(x) for x in (HERE/(bank+'-maps.jsonl')).read_bytes().splitlines()];folder=HERE/('once-'+bank);folder.mkdir(exist_ok=True);counts=Counter();changed=[]
    for i,r in enumerate(maps):
        primary=A.read(f'cold-{bank}/{i:03}.json');full=primary['arms']['H24'];base=primary['arms']['wave9'];ed=full['edits'];dest=folder/f'{i:03}.json'
        if not ed or len(ed)==1:
            single=full['status'];ticks=full['steps']
        else:
            if not dest.exists():
                t=ed[0][0];aa=bytearray(bytes.fromhex(full['actions'])[:t+1]);e=make_environment(r);prior=(None,None);seen={}
                for a in aa:
                    o=e.view;prior=(o.fuel_distance,o.repair_distance);e.step(MOVES[a])
                while e.status==Status.RUNNING:
                    v=e.view;key=(v,prior,e.steps%2);start=seen.get(key)
                    if start is None:seen[key]=e.steps
                    else:
                        period=e.steps-start;times=(e.limit-e.steps-1)//period
                        if times:aa.extend(bytes(aa[start:])*times);e.steps+=times*period
                    a=decide(v,prior);prior=(v.fuel_distance,v.repair_distance);e.step(MOVES[a]);aa.append(a)
                assert replay(r,aa)==e.status.name and len(aa)==e.steps
                save(dest,dict(status=e.status.name,steps=e.steps,actions=aa.hex(),first_edit=ed[0]))
            one=json.loads(dest.read_bytes());single=one['status'];ticks=one['steps']
        before=base['status']=='SUCCESS';after=single=='SUCCESS';repeated=full['status']=='SUCCESS'
        counts.update(maps=1,wave9=int(before),once=int(after),repeated=int(repeated),once_gain=int(after and not before),once_loss=int(before and not after),multiple=int(len(ed)>1),any_intervention=int(bool(ed)))
        if len({before,after,repeated})>1:
            changed.append(dict(index=i,geometry=r['geometry'],tier=r['tier'],baseline=base['status'],once=single,repeated=full['status'],ticks=[base['steps'],ticks,full['steps']],interventions=len(ed),first=ed[0] if ed else None))
    save(HERE/f'once-{bank}-audit.json',dict(counts=counts,changed=changed));print(bank,dict(counts),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank',choices=('pick','first','second'));run(p.parse_args().bank)
