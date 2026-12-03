"""Independently call the published policy on stock observations and replay recorded actions."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import argparse,gzip,json,os,sys
from es_banks import HERE,DEST,DIP,RUN,LAB,GEN,fingerprints,panel,put,sha
from es_drive import Board,Environment,Status,level,end,verify,reset
from es_search import path
import es_policy as P
def audit_banks():
    known=set(gzip.open(HERE/'excluded.txt.gz','rt').read().splitlines());seen=set();splitkeys={};source={}
    w9=RUN/'wave9';base=json.loads((w9/'seal.json').read_bytes())
    for k,h in base['extra_train'].items():
        file=(w9/k).resolve();assert sha(file)==h;ids=fingerprints(file);source[str(file)]=dict(identifiable_geometry_count=len(ids),sha256=h);seen|=ids
    training=set()
    for s in ['pilot']+[f'round-{i}' for i in range(1,8)]:
        ids={r['geometry'] for r in panel(s)};assert len(ids)==24 and not training&ids;training|=ids
    assert len(training)==192
    for f in (LAB/'projects').glob('diplom-rl90-*/*/*-maps.jsonl'):
        if f.parent!=HERE:seen.update(fingerprints(f))
    historical=seen.copy();used=set()
    for s,seed in [('pick',893353103),('hold-1',893353101),('hold-2',893353102)]:
        rr=panel(s);ids={r['geometry'] for r in rr};assert len(ids)==100 and not ids&(known|seen|used|training)
        GEN.SEED=seed
        for new,archived in zip(GEN.generate(known|used),rr,strict=True):
            new['name']=f'episode-search-{seed}-'+new['name'];assert new==archived
        used.update(ids);splitkeys[s]=dict(seed=seed,identical_regeneration=100,overlaps=0)
    put(HERE/'generation-proof.json',dict(split=splitkeys,training_distinct=len(training),exclusion_count=len(known),other_checked=len(historical),W9_ancestry=source,W9_seal=sha(w9/'seal.json'),qualification='All listed files hash checked. When an ancestor has no geometry field, its file digest is verified and direct row matching cannot be performed for that file.'))
def make_seal():
    parent=RUN/'wave9';old=json.loads((parent/'seal.json').read_bytes());files={}
    for n,h in old['files'].items():
        f=(parent/n).resolve();assert sha(f)==h;files[os.path.relpath(f,DEST).replace(os.sep,'/')]=h
    for n in ['es_policy.py','public_distances.dll','primary-weights.json']:files[n]=sha(HERE/n)
    put(HERE/'seal.json',dict(entry='es_policy',weights='primary-weights.json',pythonpath=['.'],files=dict(sorted(files.items())),extra_train={os.path.relpath((parent/n).resolve(),DEST).replace(os.sep,'/'):h for n,h in old['extra_train'].items()}|{s+'-maps.jsonl':sha(HERE/(s+'-maps.jsonl')) for s in ['pilot','pick']+[f'round-{i}' for i in range(1,8)]}))
def installed():
    spec=spec_from_file_location('installed_frozen_es_policy',DEST/'es_policy.py');module=module_from_spec(spec);spec.loader.exec_module(module);return module
def logical_arm(row,arm,weight,expected=None,policy=None):
    module=policy or installed();controller=module.load(weight)
    stock=P.first_combined.load((P.BASE/'selection.json').read_bytes()) if arm=='W9' else None
    e=Environment(level(row),health_period=2);moves=bytearray();stock_checks=route_checks=0
    while e.status is Status.RUNNING:
        v=e.view
        if arm=='primary' and e.steps in (0,24,72):
            x,y=v.position;goal=(x+v.dx,y+v.dy)
            assert (module.routes(v.memory,goal)==module.fallback(v.memory,goal)).all();route_checks+=1
        if stock is None:move=controller.choose(v)
        else:
            s=stock.scores(v);q=controller.scores(v);assert s.shape==q.shape and s.dtype==q.dtype and s.tobytes()==q.tobytes()
            stock_checks+=1;move=module.MOVES[int(q.argmax())]
        a=module.MOVES.index(move);moves.append(a)
        if expected is not None:assert a==expected[len(moves)-1]
        e.step(move)
    if expected is not None:assert moves==expected
    terminal=end(e);verify(Board(row),moves,terminal)
    return dict(terminal=terminal,actions_sha256=sha256(moves).hexdigest(),stock_score_byte_checks=stock_checks,public_route_arrays_verified=route_checks)
def replicate(job):
    split,i,row=job;folder=HERE/(split+'-repeat');folder.mkdir(exist_ok=True);target=folder/f'{i:03}.json'
    if target.is_file():return
    ref=json.loads((HERE/split/f'{i:03}.json').read_bytes());assert row['geometry']==ref['geometry'];checks={}
    for arm in ['W9','initial','primary','random']:
        reset();module=installed();p=path(ref,arm);r=logical_arm(row,arm,(DEST/(arm+'-weights.json')).read_bytes(),bytes.fromhex(p['actions']),module)
        assert r['terminal']==p['terminal'];checks[arm]=r
    put(target,dict(geometry=row['geometry'],arms=checks))
def causal(job):
    s,i,row=job;folder=HERE/'multiple-decisions';folder.mkdir(exist_ok=True);target=folder/f'{s}-{i:02}.json'
    if target.exists():return
    reset();cfg=json.loads((HERE/'primary-weights.json').read_bytes())['theta'];cs={}
    for arm in ['W9','full','first-only','skip-first']:
        c=P.Controller(cfg);e=Environment(level(row),health_period=2);tape=bytearray();proposals=bytearray();first=None;changed=0
        while e.status is Status.RUNNING:
            v=e.view;pair=c.previous if v.last_move is not None else (None,None);w=int(P.baseline(v,pair).argmax());proposal=P.MOVES.index(c.choose(v))
            action=w
            if w!=proposal:
                if arm=='full' or arm=='first-only' and first is None or arm=='skip-first' and first is not None:action=proposal
                if first is None:first=e.steps
            proposals.append(proposal);tape.append(action);changed+=action!=w;e.step(P.MOVES[action])
        terminal=end(e);verify(Board(row),tape,terminal);cs[arm]=dict(terminal=terminal,actions=tape.hex(),proposals=proposals.hex(),first_disagreement=first,applied_changes=changed)
    put(target,dict(geometry=row['geometry'],tier=row['tier'],arms=cs))
def train_repeat(job):
    s,i,row=job;folder=HERE/'training-repeat';folder.mkdir(exist_ok=True);target=folder/f'{s}-{i:02}.json'
    if target.exists():return
    cfg=json.loads((HERE/(s+'-configs.json')).read_bytes());sample=json.loads((HERE/s/f'{i:03}.json').read_bytes());assert sample['geometry']==row['geometry']
    j=(int(s.split('-')[1])-1)%6;names=['W9']+[a+t for a in ['ES0','RS0','ES1','RS1'] for t in ['',f'-{j}-0',f'-{j}-1']]
    checked={}
    for n in names:
        reset();p=path(sample,n);weight=json.dumps(dict(theta=cfg[n])).encode();res=logical_arm(row,n,weight,bytes.fromhex(p['actions']));assert res['terminal']==p['terminal'];checked[n]=res
    put(target,dict(geometry=row['geometry'],tier=row['tier'],checks=checked))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('banks','seal','repeat','causal','training-repeat'));ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    if a.stage=='banks':return audit_banks()
    if a.stage=='seal':return make_seal()
    if a.stage=='training-repeat':
        jobs=[]
        for k in range(1,json.loads((HERE/'training-done.json').read_bytes())['rounds']+1):
            s=f'round-{k}';rr=panel(s)
            for tier in ['H3','H4']:
                i=next(i for i,r in enumerate(rr) if r['tier']==tier);jobs.append((s,i,rr[i]))
    else:jobs=[(s,i,row) for s in (['hold-1','hold-2'] if a.stage=='repeat' else ['pilot']+[f'round-{k}' for k in range(1,8)]) for i,row in enumerate(panel(s))]
    fn={'repeat':replicate,'causal':causal,'training-repeat':train_repeat}[a.stage]
    with ProcessPoolExecutor(a.workers) as pool:
        for k,f in enumerate(as_completed([pool.submit(fn,j) for j in jobs]),1):
            f.result()
            if k%25==0 or k==len(jobs):print(a.stage,k,'/',len(jobs),flush=True)
if __name__=='__main__':main()
