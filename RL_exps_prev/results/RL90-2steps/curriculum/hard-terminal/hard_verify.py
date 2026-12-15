"""Independent fresh-controller replay. Every sampled branch is reproduced to its actual terminal."""
from hashlib import sha256
from pathlib import Path
import gzip,importlib,json,sys
from hard_banks import HERE,RUN,DIP,CONTACT,GEN,FRESH,put,sha,rows,panel
import torch
import contact_policy
import first_combined
from contact_data import level
from maze.environment import Environment,Status
MOVES=contact_policy.MOVES
DEST=RUN/'curriculum/hard-terminal'
def state(e):return [e.status.name,*e.position,e.fuel,e.health,e.steps,e.refuels,e.repairs]
def stock():return first_combined.load((RUN/'wave9/selection.json').read_bytes())
def training(stage):
    wanted={'fit':[0,7,15],'val':[0,3],'student':[16,17],'extension':[19,85,157]}[stage];checks=[];new=0
    for j in wanted:
        for i in (4,29,54,79):
            f=HERE/'branches'/f'{stage}-{j:03}-{i:03}.json'
            if not f.exists():continue
            rec=json.loads(f.read_bytes());row=rows(FRESH/f'{"valid" if stage=="val" else "train"}-{j:03}.jsonl')[i]
            assert rec['geometry']==row['geometry']
            if not rec['states']:continue
            st=rec['states'][(i+j)%len(rec['states'])];pre=bytes.fromhex(st['prefix'])
            for key,act in st['actions'].items():
                ci=stock();e=Environment(level(row),health_period=2)
                for a in pre:
                    expected=int(ci.scores(e.view).argmax())
                    if stage!='student':assert a==expected
                    e.step(MOVES[a])
                aa=bytes.fromhex(act['actions'])
                for k,a in enumerate(aa):
                    assert e.status is Status.RUNNING;expected=int(ci.scores(e.view).argmax())
                    if k:assert a==expected
                    else:assert a==int(key) and expected==st['W9']
                    e.step(MOVES[a])
                assert state(e)==act['terminal']
                checks.append(dict(geometry=rec['geometry'],fork=st['step'],first=int(key),length=len(aa),terminal=state(e),action_sha256=sha256(aa).hexdigest()))
    put(HERE/('independent-branches-'+stage+'.json'),dict(checks=checks,ordinary_continuation_moves=sum(r['length']-1 for r in checks)))
def generate():
    known=set(gzip.open(HERE/'exclusions.txt.gz','rt',encoding='ascii').read().splitlines());seed=json.loads((HERE/'seed-amendment.json').read_bytes())['prospective_replacement'];checked={}
    for s in ('pick','hold-1','hold-2'):
        GEN.SEED=seed[s];maps=panel(s)
        for r,old in zip(GEN.generate(known),maps,strict=True):
            r['name']='curriculum-'+str(seed[s])+'-'+r['name'];assert r==old
        known.update(r['geometry'] for r in maps);checked[s]=[seed[s],len(maps)]
    put(HERE/'seed-replay.json',checked)
def held(s,lane,lanes):
    fr=json.loads((HERE/'freeze.json').read_bytes());sys.path.insert(0,str(DEST));policy=importlib.import_module('hard_policy')
    assert Path(policy.__file__).resolve()==(DEST/'hard_policy.py').resolve()
    seals={k:json.loads((DEST/('seal.json' if k==fr['primary'] else k+'-seal.json')).read_bytes()) for k in (fr['primary'],'uniform')}
    for z in seals.values():assert all(sha((DEST/n).resolve())==h for n,h in z['files'].items())
    output=HERE/('repeat-'+s);output.mkdir(exist_ok=True)
    for i,row in enumerate(panel(s)):
        if i%lanes!=lane:continue
        f=output/f'{i:03}.json'
        if f.exists():continue
        expected=json.loads((HERE/s/f'{i:03}.json').read_bytes())['arms'];checks={}
        for arm in [*seals,*(['W9'] if i%13==0 else [])]:
            c=stock() if arm=='W9' else policy.load((DEST/seals[arm]['weights']).read_bytes())
            e=Environment(level(row),health_period=2);seq=bytearray()
            while e.status is Status.RUNNING:
                move=MOVES[int(c.scores(e.view).argmax())] if arm=='W9' else c.choose(e.view)
                seq.append(MOVES.index(move));e.step(move)
            target=expected[arm];assert state(e)==target['terminal'] and seq.hex()==target['actions']
            checks[arm]=dict(steps=e.steps,terminal=state(e),action_sha256=sha256(seq).hexdigest())
        put(f,dict(i=i,geometry=row['geometry'],tier=row['tier'],checks=checks));policy.public.cache_clear()
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='seeds':generate()
    elif sys.argv[1]=='training':training(sys.argv[2])
    else:held(sys.argv[1],*map(int,sys.argv[2:]))
