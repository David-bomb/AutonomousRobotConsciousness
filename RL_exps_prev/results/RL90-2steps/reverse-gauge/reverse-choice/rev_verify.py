"""Independent stock ABI executions and offline reconstruction of every reported reverse direction."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import gzip,importlib,json,sys
from rev_banks import HERE,DEST,DIP,RUN,LAB,FRESH,FIT,VALID,GEN,SEEDS,KEY,rows,panel,put,sha
from hard_banks import CONTACT
sys.path[:0]=[str(RUN/'wave9'),str(CONTACT),str(DIP)]
import first_combined
import torch
from contact_data import level
from contact_audit import Board,full_replay
from maze.environment import Environment,Status
from maze.interface import Move
from maze.grid import wave,locations
MOVES=tuple(Move);DELTAS=tuple(m.value for m in MOVES)
def end(e):return [e.status.name,*e.position,e.fuel,e.health,e.steps,e.refuels,e.repairs]
def w9():return first_combined.load((RUN/'wave9/selection.json').read_bytes())
def levels(s,j):return rows(FRESH/f'{"train" if s=="fit" else "valid"}-{j:03}.jsonl')
def directions(row):
    grid=tuple(row['grid']);return [{p:d for p,d,_ in wave(grid,locations(grid,k))} for k in 'FR']
def audit_meta(s):
    counts=Counter();checkhash=sha256();gains=Counter();losses=Counter();geo={}
    for j in FIT if s=='fit' else VALID:
        for i,r in enumerate(levels(s,j)):
            raw=json.loads((HERE/'branches'/f'{s}-{j:03}-{i:03}.json').read_bytes());assert raw['geometry']==r['geometry'];counts['geometries']+=1
            b=Board(r);ds=directions(r);base=bytes.fromhex(raw['baseline']);ref=full_replay(b,base)
            assert [ref['outcome'],*ref['terminal'],ref['steps'],ref['refuels'],ref['repairs']]==raw['terminal']
            lookup={z['step']:z for z in raw['states']};candidates=[];st=b.origin();previous=None;last=None;all_counts=Counter();cells={'joint':set(),'fuel-only':set()}
            for t,a in enumerate(base):
                p,f,h,_=st;xy=tuple(b.pos(p))
                if previous is not None:
                    if previous==xy:all_counts['blocked_last']+=1
                    else:
                        all_counts['moved_last']+=1;fd=ds[0][xy]-ds[0][previous];rd=ds[1][xy]-ds[1][previous]
                        if fd==1:
                            typ='joint' if rd==1 else 'fuel-only';back=DELTAS.index((previous[0]-xy[0],previous[1]-xy[1]))
                            assert tuple(-v for v in DELTAS[last])==DELTAS[back]
                            all_counts[typ+'_all']+=1
                            if back==a:all_counts[typ+'_already_back']+=1
                            else:
                                all_counts[typ+'_disagree']+=1;cells[typ].add(xy);candidates.append((t,xy,typ,min(f-ds[0][xy],2*h-1-ds[1][xy])))
                if t in lookup:
                    z=lookup[t];alt=bytes.fromhex(z['reverse_suffix']);back=alt[0];inv,_,_=b.go(st,back);newxy=tuple(b.pos(inv[0]));counts['checked_first_moves']+=1
                    assert newxy==previous and xy!=previous and t>0 and z['moved'] and z['executed_last']==base[t-1] and back!=a==z['W9']
                    readings=[d[xy] for d in ds];old=[d[previous] for d in ds]
                    assert list(xy)==z['position'] and list(previous)==z['previous_position']==z['reverse_position']
                    assert readings==z['readings'] and old==z['previous_readings']==z['reverse_readings'] and readings[0]-old[0]==1
                    assert (readings[1]-old[1]==1)==(z['kind']=='joint')
                    rr=full_replay(b,base[:t]+alt);te=[rr['outcome'],*rr['terminal'],rr['steps'],rr['refuels'],rr['repairs']]
                    assert te==z['terminal_reverse'] and raw['terminal']==z['terminal_W9'];val=int(te[0]=='SUCCESS')-int(raw['terminal'][0]=='SUCCESS');assert val==z['reward_change']
                    if val>0:gains[z['kind']]+=1
                    if val<0:losses[z['kind']]+=1
                    counts['forced_suffix_moves']+=len(alt);counts['baseline_suffix_moves']+=len(base)-t
                    checkhash.update(r['geometry'].encode()+t.to_bytes(4,'little')+bytes([a,back,val+1]))
                previous=xy;last=a;st,_,_=b.go(st,a)
            for kind in cells:all_counts[kind+'_distinct_disagreement_cells']=len(cells[kind])
            assert all_counts==Counter(raw['counts']);counts['natural_steps']+=len(base)
            # Independent three-pass schedule; rank by flags, public slack, chronological order.
            chosen=[];used=set()
            for sequence in ([z for z in candidates if z[2]=='joint'],[z for z in candidates if z[2]=='fuel-only']):
                rem=next((z for z in sequence if z[1] not in used),None)
                if rem is not None:chosen.append(rem);used.add(rem[1])
            for z in sorted(candidates,key=lambda u:(u[2]!='joint',u[3],u[0])):
                if len(chosen)>=3:break
                if z[1] not in used:chosen.append(z);used.add(z[1])
            assert sorted(z[0] for z in chosen)==sorted(lookup)
    put(HERE/('independent-physics-'+s+'.json'),dict(counts=counts,paired_gains=gains,paired_losses=losses,paired_digest=checkhash.hexdigest()))
def official_training(s):
    checks=[];moves=0;natural=[]
    for j in ([0,7,19,64,71] if s=='fit' else [0,3,7]):
        for i in [3,28,53,78]:
            row=levels(s,j)[i];z=json.loads((HERE/'branches'/f'{s}-{j:03}-{i:03}.json').read_bytes());base=bytes.fromhex(z['baseline'])
            original=w9();scene=Environment(level(row),health_period=2)
            for recorded in base:
                assert scene.status is Status.RUNNING and int(original.scores(scene.view).argmax())==recorded
                scene.step(MOVES[recorded])
            assert end(scene)==z['terminal'];natural.append(dict(geometry=row['geometry'],steps=len(base),terminal=end(scene),digest=sha256(base).hexdigest()))
            for rec in z['states']:
                c=w9();e=Environment(level(row),health_period=2);t=rec['step'];seq=base[:t]+bytes.fromhex(rec['reverse_suffix']);prev=None
                for pos,a in enumerate(seq):
                    proposal=int(c.scores(e.view).argmax())
                    if pos==t:
                        assert e.moved is True and proposal==rec['W9']!=a==rec['reverse'] and tuple(rec['previous_position'])==prev
                        old=(e.view.fuel_distance,e.view.repair_distance);before=e.position;e.step(MOVES[a]);assert e.position==prev
                        assert [e.view.fuel_distance,e.view.repair_distance]==rec['previous_readings'] and old[0]==e.view.fuel_distance+1;prev=before
                    else:assert proposal==a;prev=e.position;e.step(MOVES[a]);moves+=1
                assert end(e)==rec['terminal_reverse'];checks.append(dict(geometry=row['geometry'],time=t,kind=rec['kind'],length=len(seq),digest=sha256(seq).hexdigest(),terminal=end(e)))
    put(HERE/('official-training-'+s+'.json'),dict(cases=len(checks),genuine_W9_proposals=moves,ordinary_cold_moves=sum(r['steps'] for r in natural),ordinary=natural,checks=checks))
def held(s,lane,lanes):
    sys.path.insert(0,str(DEST));mod=importlib.import_module('rev_policy');assert Path(mod.__file__).resolve()==(DEST/'rev_policy.py').resolve()
    seal=json.loads((DEST/'seal.json').read_bytes());assert all(sha((DEST/k).resolve())==v for k,v in seal['files'].items());payload=(DEST/'weights.json').read_bytes()
    out=HERE/('repeat-'+s);out.mkdir(exist_ok=True)
    for i,r in enumerate(panel(s)):
        if i%lanes!=lane:continue
        dest=out/f'{i:03}.json'
        if dest.exists():continue
        original=json.loads((HERE/s/f'{i:03}.json').read_bytes());assert original['geometry']==r['geometry'];bank={}
        for arm,expect in original['arms'].items():
            c=w9() if arm=='W9' else mod.load(payload if arm=='primary' else json.dumps({'method':arm}).encode())
            check_stock=w9().solver;e=Environment(level(r),health_period=2);aa=bytearray();prevpos=None;previous=(None,None)
            marks={m[0]:m for m in expect['reversals']};checked=0
            while e.status is Status.RUNNING:
                v=e.view;action=MOVES[int(c.scores(v).argmax())] if arm=='W9' else c.choose(v);a=MOVES.index(action)
                mark=marks.get(e.steps);pos=e.position;h=(v.fuel_distance,v.repair_distance)
                if mark is not None:
                    assert v.moved is True and a==mark[4] and DELTAS[a]==(prevpos[0]-pos[0],prevpos[1]-pos[1])
                    assert int(check_stock.scores(v,previous).argmax())==mark[3]!=a
                    assert mark[5]==MOVES.index(v.last_move) and list(previous)==mark[10:12] and list(h)==mark[8:10]
                aa.append(a);e.step(action)
                if mark is not None:
                    assert e.moved and e.position==prevpos and (e.view.fuel_distance,e.view.repair_distance)==previous
                    assert previous[0]+1==h[0] and (previous[1]+1==h[1])==(mark[12]=='joint');checked+=1
                prevpos,previous=pos,h
            assert checked==len(marks) and aa.hex()==expect['actions'] and end(e)==expect['terminal'];bank[arm]=dict(terminal=end(e),verified_reversals=checked,actions_sha256=sha256(aa).hexdigest())
        put(dest,dict(index=i,geometry=r['geometry'],checks=bank));mod.baseline.cache_clear();mod.known_goals.cache_clear()
def fingerprints():
    initial=set(gzip.open(HERE/'excluded.txt.gz','rt',encoding='ascii').read().splitlines());seen=set();man={}
    recent={f for f in (LAB/'projects').glob('diplom-rl90-*/*/*-maps.jsonl') if f.parent.resolve()!=HERE}
    ancestors=json.loads((RUN/'wave9/seal.json').read_bytes())['extra_train'];recent|={(RUN/'wave9'/k).resolve() for k in ancestors}
    explicit=set();sources={}
    for f in sorted(recent):
        with f.open('rb') as stream:ids={m[1].decode() for l in stream if (m:=KEY.search(l))}
        explicit|=ids;sources[str(f)]=[len(ids),sha256('\n'.join(sorted(ids)).encode()).hexdigest()]
    for s,k in SEEDS.items():
        GEN.SEED=k;rr=panel(s);ids={r['geometry'] for r in rr};assert len(ids)==100 and not ids&(initial|seen|explicit)
        for generated,old in zip(GEN.generate(initial|seen),rr,strict=True):
            generated['name']=f'reverse-{k}-'+generated['name'];assert generated==old
        seen|=ids;man[s]=[k,len(ids),0]
    put(HERE/'generation-proof.json',dict(banks=man,prior_union=len(initial),additional_checked_union=len(explicit),additional_sources=sources,W9_seal=sha(RUN/'wave9/seal.json')))
if __name__=='__main__':
    torch.set_num_threads(1);s=sys.argv[1]
    if s=='seeds':fingerprints()
    elif s=='physics':audit_meta(sys.argv[2])
    elif s=='training':official_training(sys.argv[2])
    else:held(s,*map(int,sys.argv[2:]))
