"""Fresh public-policy instances, full physical trajectories, and independent resource replay."""
import argparse,hashlib,importlib,json,sys,time
from collections import Counter
from common_run import *
from entry import load
J=sys.modules['_diplom_joint_history_future_model']
PHYS=importlib.import_module('results.RL90-2steps.belief-rollout.closed-loop-worlds.check_actual')
def stable_state(r,aa):
    grid=''.join(r['grid']);w=len(r['grid'][0]);goal=grid.index('B');p=grid.index('A');f=r['fuel'];h=r['health'];n=ref=rep=0;s='RUNNING'
    for move in aa:
        assert s=='RUNNING';old=p;p,f,h,n,s=PHYS.advance(grid,w,p,f,h,n,move,goal)
        ref+=p!=old and grid[p]=='F';rep+=p!=old and grid[p]=='R'
    assert s!='RUNNING'
    return [s,[p%w,p//w],f,h,n,ref,rep]
def configs():
    z=read(P/'freeze.json');out={m:(P/v['file']).read_bytes() for m,v in z['modes'].items()}
    assert Path(J.__file__).resolve()==(P/'joint_model.py').resolve() and all(sha(P/f)==v['sha256'] for f,v in z['files'].items())
    assert all(hashlib.sha256(b).hexdigest()==z['modes'][m]['sha256'] for m,b in out.items());return out
def ride(row,blob,one=False):
    controller=load(blob);assert controller.previous==(None,None);env=J.pc.env(row);aa=bytearray();edits=[];seen=(None,None);clock=time.perf_counter()
    while env.status is J.Status.RUNNING:
        v=env.view;own=J.w9(v,seen);a=own if one and edits else int(controller.scores(v).argmax())
        if not (one and edits):assert controller.previous==(v.fuel_distance,v.repair_distance)
        if a!=own:
            assert J.paired.applicable(v,seen) and int(J.paired.original(v,seen,own)[0])==a
            edits.append(dict(t=env.steps,position=v.position,own=own,action=a,observation=J.core.pack(v,seen)))
        aa.append(a);seen=(v.fuel_distance,v.repair_distance);env.step(J.MOVES[a])
    state=[env.status.name,list(env.position),env.fuel,env.health,env.steps,env.refuels,env.repairs]
    assert state==stable_state(row,aa)
    return dict(status=state[0],state=state,actions=aa.hex(),edits=edits,seconds=time.perf_counter()-clock)
def parity(offset,stride):
    blobs=configs();folder=P/'parity';folder.mkdir(exist_ok=True)
    for bank in ('pick','first','second'):
        rr=[json.loads(s) for s in (OLD/'banks'/(bank+'.jsonl')).read_bytes().splitlines()]
        order=[t*25+j for j in range(25) for t in range(4)]
        for i in order[offset::stride]:
            dest=folder/f'{bank}-{i:03}.json'
            if dest.exists():continue
            row=rr[i];original=read(OLD/('physical-'+bank)/f'{i:03}.json')
            tr=ride(row,blobs['raw-H24']);old=original['arms']['raw-H24']
            assert row['geometry']==original['geometry'] and (tr['status'],tr['actions'])==(old['status'],old['actions'])
            assert [e['t'] for e in tr['edits']]==[e['step'] for e in old['edits']]
            write(dest,dict(bank=bank,index=i,geometry=row['geometry'],steps=len(bytes.fromhex(tr['actions'])),terminal=tr['state'],edits=len(tr['edits']),
                            previous_sha=hashlib.sha256(bytes.fromhex(old['actions'])).hexdigest(),reproduced_sha=hashlib.sha256(bytes.fromhex(tr['actions'])).hexdigest()))
        print('parity',offset,bank,flush=True)
def parity_gate():
    files=sorted((P/'parity').glob('*.json'));assert len(files)==300
    rr=[read(f) for f in files];assert all(x['previous_sha']==x['reproduced_sha'] for x in rr)
    assert len({x['geometry'] for x in rr})==300
    write(P/'parity-gate.json',dict(passed=True,maps=len(rr),commands=sum(x['steps'] for x in rr),altered=sum(x['edits'] for x in rr),evidence=sha(P/'freeze.json'),
            linked_source=sha(OLD/'delivery.json'),sums={b:sum(x['terminal'][0]=='SUCCESS' for x in rr if x['bank']==b) for b in ('pick','first','second')}))
def rows(bank):
    if bank=='dev':
        assert read(P/'primary-results.json')['passed']
        f=DIP/'results/E-0016/data/dev.jsonl'
    else:
        f=P/'banks'/(bank+'.jsonl');assert sha(f)==read(P/'banks.json')['banks'][bank]['sha256']
    return [json.loads(s) for s in f.read_bytes().splitlines()]
def run(bank,offset,stride,one):
    assert read(P/'parity-gate.json')['passed'] and read(P/'concurrent-check.json')['passed'];sources=configs()
    if bank not in ('893355101','893355102'):assert read(P/'primary-results.json')['passed']
    if one:assert (P/'primary-results.json').exists() and bank in ('893355101','893355102')
    rr=rows(bank);assert len(rr)==100;folder=P/(('single-' if one else 'physical-')+bank);folder.mkdir(exist_ok=True)
    order=[25*t+j for j in range(25) for t in range(4)]
    for i in order[offset::stride]:
        dest=folder/f'{i:03}.json'
        if dest.exists():continue
        r=rr[i]
        if one:
            natural=read(P/('physical-'+bank)/dest.name)
            raw=natural['arms']['raw-H24']
            if len(raw['edits'])<=1:
                # Deterministic trajectories coincide until a second action would differ; rerun the real public entry anyway.
                assert (raw['actions']==natural['arms']['wave9']['actions'])==(len(raw['edits'])==0)
            arms={'one':ride(r,sources['raw-H24'],True)}
        else:arms={m:ride(r,b) for m,b in sources.items()}
        write(dest,dict(index=i,geometry=r['geometry'],tier=r.get('tier'),arms=arms))
    print('complete',bank,offset,'one' if one else 'natural',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('parity','parity-gate','run','one'));p.add_argument('bank',nargs='?');p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args()
    if a.mode=='parity':parity(a.offset,a.stride)
    elif a.mode=='parity-gate':parity_gate()
    else:run(a.bank,a.offset,a.stride,a.mode=='one')
