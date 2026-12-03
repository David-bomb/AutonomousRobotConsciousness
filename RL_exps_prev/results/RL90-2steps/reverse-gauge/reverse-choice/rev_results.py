"""Summarize true terminal pairs, resource strata, repeated reversals, paired gains and losses."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
from math import comb
import json,sys
from rev_banks import HERE,FIT,VALID,put,sha,panel
from contact_audit import Board,full_replay
from maze.interface import Move
ARMS=('W9','primary','joint','fuel-only','any-F','low-stock')
def load(p):return json.loads(p.read_bytes())
def interval(x):
    if x<=0:return '<=0'
    if x<=3:return '1..3'
    if x<=8:return '4..8'
    if x<=20:return '9..20'
    return '>20'
def strata(s):
    table=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)));examples=defaultdict(list);moves=Counter();matched=Counter()
    for j in FIT if s=='fit' else VALID:
        for i in range(100):
            r=load(HERE/'branches'/f'{s}-{j:03}-{i:03}.json')
            by_kind={k:[u['reward_change'] for u in r['states'] if u['kind']==k] for k in ('joint','fuel-only')}
            if all(by_kind.values()):
                matched['maps_with_both_conditions']+=1
                for k,values in by_kind.items():
                    matched[k+'_maps_with_gain']+=1 in values;matched[k+'_maps_with_loss']+=-1 in values
                matched['both_conditions_can_rescue']+=all(1 in v for v in by_kind.values())
                matched['both_conditions_can_lose']+=all(-1 in v for v in by_kind.values())
            for st in r['states']:
                fd,rd=st['readings'];fmargin=st['fuel']-fd;rmargin=2*st['health']-1-rd;y=st['reward_change'];kind=st['kind']
                direction=tuple(Move)[st['W9']].value;prior=tuple(Move)[st['executed_last']].value
                dot=sum(a*b for a,b in zip(direction,prior));turn='same direction' if direction==prior else 'acute' if dot>0 else 'right angle' if dot==0 else 'obtuse'
                for variable,g in (('fuel_stock',interval(fmargin)),('repair_stock',interval(rmargin)),('minimum_stock',interval(min(fmargin,rmargin))),('tier',r['tier']),('W9_heading_after_last_move',turn),('low_stock_gate',str(st['low_stock']))):
                    c=table[kind][variable][g];c['total']+=1;c[['loss','unchanged','gain'][y+1]]+=1
                if y:
                    examples[kind+('/gain' if y>0 else '/loss')].append(dict(geometry=r['geometry'],shard=j,tier=r['tier'],step=st['step'],cell=st['position'],actual_previous_cell=st['previous_position'],previous_readings=st['previous_readings'],readings=st['readings'],fuel_margin=fmargin,repair_margin=rmargin,baseline=st['terminal_W9'],after_return=st['terminal_reverse'],ordinary_action=st['W9'],inverse_action=st['reverse']))
                moves['ordinary_suffix']+=r['terminal'][5]-st['step'];moves['forced_suffix']+=len(st['reverse_suffix'])//2
    put(HERE/(s+'-reserve-strata.json'),dict(strata=table,counterexamples=examples,moves=moves,same_geometry_different_cells=matched))
def describe(rows):
    arms={};pairs={}
    for k in ARMS:
        vals=[x['arms'][k] for x in rows];c=Counter();changes=0;backtracks=0;revisited=0;ops=Counter();edited_maps=0
        for v in vals:
            c[v['terminal'][0]]+=1;marks=v['reversals'];changes+=len(marks);edited_maps+=bool(marks);seen=set();prev=None
            for m in marks:
                key=(*m[1:3],m[4])
                if key in seen:revisited+=1
                if prev is not None and m[0]==prev[0]+2 and m[1:3]==prev[1:3] and m[4]==prev[4]:backtracks+=1
                seen.add(key);prev=m
            ops.update(v['opportunities'])
        arms[k]=dict(outcomes=c,edits=changes,edited_maps=edited_maps,repeated_same_cell_and_reverse=revisited,repeated_two_step_bounces=backtracks,steps=sum(v['terminal'][5] for v in vals),opportunities=ops)
    for old,new in combinations(ARMS,2):
        gain=[];loss=[]
        for r in rows:
            x=r['arms'][old]['terminal'][0]=='SUCCESS';y=r['arms'][new]['terminal'][0]=='SUCCESS'
            if x!=y:(gain if y else loss).append(r['geometry'])
        n=len(gain)+len(loss)
        pairs[old+' -> '+new]=dict(gain=gain,loss=loss,net=len(gain)-len(loss),exact_two_sided_p=min(1.,2*sum(comb(n,j) for j in range(min(len(gain),len(loss))+1))/2**n) if n else 1.)
    return dict(n=len(rows),arms=arms,pairs=pairs)
def held():
    allrows=[];allrep=[];counterexamples=[];verified=Counter()
    for s in ('hold-1','hold-2'):
        cases=[]
        for i,row in enumerate(panel(s)):
            r=load(HERE/s/f'{i:03}.json');rep=load(HERE/('repeat-'+s)/f'{i:03}.json');assert rep['geometry']==r['geometry']==row['geometry'];b=Board(row)
            for arm,results in r['arms'].items():
                aa=bytes.fromhex(results['actions']);ans=full_replay(b,aa);cold=rep['checks'][arm]
                assert [ans['outcome'],*ans['terminal'],ans['steps'],ans['refuels'],ans['repairs']]==results['terminal']==cold['terminal']
                assert sha256(aa).hexdigest()==cold['actions_sha256'] and len(results['reversals'])==cold['verified_reversals']
                verified['moves']+=len(aa);verified['episodes']+=1;verified['reversals']+=cold['verified_reversals']
                if arm!='W9' and (ans['outcome']=='SUCCESS')!=(r['arms']['W9']['terminal'][0]=='SUCCESS'):
                    base=bytes.fromhex(r['arms']['W9']['actions']);t=next(j for j,(x,y) in enumerate(zip(base,aa)) if x!=y)
                    marks=results['reversals'];assert marks and marks[0][0]==t
                    counterexamples.append(dict(bank=s,tier=row['tier'],geometry=row['geometry'],arm=arm,first_divergence=marks[0],reversals=len(marks),ordinary=full_replay(b,base),modified=ans))
            cases.append(r);allrep.append(rep)
        allrows+=cases;put(HERE/(s+'-physical.json'),describe(cases)|{'tier':{t:describe([r for r in cases if r['tier']==t]) for t in ['H1','H2','H3','H4']}})
    assert len({r['geometry'] for r in allrows})==200
    put(HERE/'both-physical.json',describe(allrows)|{'tier':{t:describe([r for r in allrows if r['tier']==t]) for t in ['H1','H2','H3','H4']}})
    put(HERE/'held-counterexamples.json',counterexamples);put(HERE/'official-held.json',dict(summary=verified,records=allrep))
if __name__=='__main__':
    if sys.argv[1]=='held':held()
    else:strata(sys.argv[1])
