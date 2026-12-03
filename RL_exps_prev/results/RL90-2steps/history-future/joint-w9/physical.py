"""Every method receives a newly loaded regular controller and an independent fresh environment at A."""
import argparse,hashlib,json,sys,time
from collections import Counter
from banks import P,sha,write
from joint_entry import load
J=sys.modules['_diplom_joint_history_future_model'];MODES=J.MODES
from importlib import import_module
replay=import_module('results.RL90-2steps.belief-rollout.closed-loop-worlds.check_actual').replay
def read(f):return json.loads(f.read_bytes())
def freeze():
    assert isinstance(read(P/'physical-gate.json')['prospective'],bool);configs={}
    for name in MODES:
        cfg=dict(mode=name,width=4,threshold=.5);fn='selection.json' if name=='joint-H24' else f'selection-{name}.json'
        if (P/fn).exists():assert read(P/fn)==cfg
        else:write(P/fn,cfg)
        configs[name]=dict(file=fn,sha=sha(P/fn))
    seal=dict(configs=configs,plan_sha=sha(P/'protocol.json'),gate_sha=sha(P/'physical-gate.json'),code={n:sha(P/n) for n in ('joint_entry.py','joint_model.py')},
              parents={'capacity-filter':sha(J.DIP/'results/RL90-2steps/capacity-filter/paired-history/freeze.json'),'closed-loop':sha(J.DIP/'results/RL90-2steps/belief-rollout/closed-loop-worlds/seal.json')})
    dest=P/'freeze.json'
    if dest.exists():assert read(dest)==seal
    else:write(dest,seal)
    print('frozen',sha(dest),flush=True)
def ride(row,m,blob):
    controller=load(blob);assert controller.previous==(None,None);e=J.pc.env(row);prior=(None,None);aa=bytearray();edits=[];offers=[];clock=time.perf_counter()
    while e.status is J.Status.RUNNING:
        v=e.view;q=controller.scores(v);a=int(q.argmax());own=J.w9(v,prior)
        assert controller.previous==(v.fuel_distance,v.repair_distance)
        if J.paired.applicable(v,prior):
            offer=J.paired.original(v,prior,own)
            if offer is not None:offers.append([e.steps,own,int(offer[0]),a])
        if a!=own:
            assert offers and offers[-1]==[e.steps,own,a,a]
            edits.append(dict(step=e.steps,own=own,alternative=a,obs=J.core.pack(v,prior)))
        prior=(v.fuel_distance,v.repair_distance);e.step(J.MOVES[a]);aa.append(a)
    assert replay(row,aa)==e.status.name and len(aa)==e.steps
    return dict(status=e.status.name,actions=aa.hex(),steps=e.steps,fuel=e.fuel,health=e.health,offers=offers,edits=edits,seconds=time.perf_counter()-clock)
def run(bank,offset,stride):
    assert read(P/'physical-gate.json')['prospective']
    while offset==1 and (P/'qa-started.json').exists() and not (P/'qa-slot-released.json').exists():time.sleep(10)
    conf=read(P/'freeze.json');folder=P/('physical-'+bank);folder.mkdir(exist_ok=True);rows=[json.loads(x) for x in (P/'banks'/(bank+'.jsonl')).read_bytes().splitlines()]
    files={m:(P/c['file']).read_bytes() for m,c in conf['configs'].items()}
    assert all(hashlib.sha256(b).hexdigest()==conf['configs'][m]['sha'] for m,b in files.items())
    order=[j+25*t for j in range(25) for t in (range(4) if j%2==0 else reversed(range(4)))]
    for count,i in enumerate(order[offset::stride]):
        dest=folder/f'{i:03}.json'
        if not dest.exists():
            row=rows[i];out={m:ride(row,m,blob) for m,blob in files.items()};write(dest,dict(index=i,geometry=row['geometry'],tier=row['tier'],arms=out))
        if count%10==0:print(bank,offset,count,flush=True)
def summarize(bank):
    rr=[read(f) for f in sorted((P/('physical-'+bank)).glob('*.json'))];assert len(rr)==100;out={}
    for m in MODES:
        wins=[];loss=[];hist=Counter()
        for r in rr:
            z=r['arms'][m];old=r['arms']['wave9'];a=z['status']=='SUCCESS';b=old['status']=='SUCCESS'
            hist.update(maps=1,success=int(a),actions=z['steps'],edits=len(z['edits']),changed_trip=int(z['actions']!=old['actions']),offers=len(z['offers']))
            if a!=b:(wins if a else loss).append(dict(index=r['index'],geometry=r['geometry'],tier=r['tier'],old=old['status'],new=z['status'],edits=[e['step'] for e in z['edits']]))
        out[m]=dict(counts=hist,gains=wins,losses=loss,net=len(wins)-len(loss))
    write(P/f'{bank}-results.json',out);print(bank,{m:z['counts']['success'] for m,z in out.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('freeze','run','summarize'));p.add_argument('bank',nargs='?',choices=('pick','first','second'));p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args()
    if a.mode=='freeze':freeze()
    elif a.mode=='run':run(a.bank,a.offset,a.stride)
    else:summarize(a.bank)
