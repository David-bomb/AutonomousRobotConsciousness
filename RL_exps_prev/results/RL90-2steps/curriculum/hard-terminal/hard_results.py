"""Geometry-paired terminal results, difficulty labels joined only after complete trajectories."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
from math import comb
import json,sys
from hard_banks import HERE,put,sha,panel
from contact_audit import Board,full_replay
def read(p):return json.loads(p.read_bytes())
def summarize(rows):
    arms=['W9','uniform','hard-mix','curriculum','primary-seed-1','primary-seed-2'];counts={}
    assert all(set(r['arms'])==set(arms) for r in rows)
    for a in arms:
        vals=[r['arms'][a] for r in rows]
        counts[a]=dict(outcomes=dict(Counter(v['terminal'][0] for v in vals)),steps=sum(v['terminal'][5] for v in vals),edits=sum(len(v['changes']) for v in vals),changed_maps=sum(bool(v['changes']) for v in vals))
    pairs={}
    for x,y in combinations(arms,2):
        gain=[];loss=[]
        for r in rows:
            old=r['arms'][x]['terminal'][0]=='SUCCESS';new=r['arms'][y]['terminal'][0]=='SUCCESS'
            if new!=old:(gain if new else loss).append(r['geometry'])
        g,l=len(gain),len(loss);n=g+l
        p=min(1.,2*sum(comb(n,k) for k in range(min(g,l)+1))/2**n) if n else 1.
        pairs[x+' -> '+y]=dict(gain=gain,loss=loss,net=g-l,exact_two_sided_discordance_p=p)
    return dict(n=len(rows),arms=counts,paired=pairs)
def held():
    fr=read(HERE/'freeze.json');rr=[];examples=[];rep=[]
    for split in ('hold-1','hold-2'):
        bank=[];maps=panel(split)
        for i,m in enumerate(maps):
            r=read(HERE/split/f'{i:03}.json');assert r['geometry']==m['geometry'] and r['tier']==m['tier'];b=Board(m)
            replay=read(HERE/('repeat-'+split)/f'{i:03}.json');assert replay['geometry']==m['geometry'];rep.append(replay)
            for a,v in r['arms'].items():
                path=bytes.fromhex(v['actions']);s=full_replay(b,path)
                assert [s['outcome'],*s['terminal'],s['steps'],s['refuels'],s['repairs']]==v['terminal']
                if a in replay['checks']:assert replay['checks'][a]['action_sha256']==sha256(path).hexdigest() and replay['checks'][a]['terminal']==v['terminal']
            names=('W9','uniform',fr['primary'])
            for baseline in names[:2]:
                old=r['arms'][baseline];new=r['arms'][names[2]]
                if (old['terminal'][0]=='SUCCESS')==(new['terminal'][0]=='SUCCESS'):continue
                aa,bb=bytes.fromhex(old['actions']),bytes.fromhex(new['actions']);t=next(j for j,(a,c) in enumerate(zip(aa,bb)) if a!=c)
                before=b.origin()
                for action in aa[:t]:before=b.go(before,action)[0]
                examples.append(dict(split=split,geometry=m['geometry'],tier=m['tier'],reference=baseline,primary=names[2],first_difference=t,position=b.pos(before[0]),fuel=before[1],health=before[2],actions_at_fork=[aa[t],bb[t]],old=full_replay(b,aa),new=full_replay(b,bb)))
            bank.append(r)
        rr+=bank;put(HERE/(split+'-physical.json'),summarize(bank)|{'tiers':{t:summarize([r for r in bank if r['tier']==t]) for t in ('H1','H2','H3','H4')}})
    assert len({r['geometry'] for r in rr})==200
    tabs=summarize(rr);tabs['tiers']={t:summarize([r for r in rr if r['tier']==t]) for t in ('H1','H2','H3','H4')}
    put(HERE/'both-physical.json',tabs);put(HERE/'counterexamples.json',examples)
    by=defaultdict(Counter)
    for m in rep:
        for a,v in m['checks'].items():by[a]['episodes']+=1;by[a]['steps']+=v['steps']
    put(HERE/'official-replay.json',dict(regimes=by,records=rep))
    print(fr['primary'],{a:v['outcomes'] for a,v in tabs['arms'].items()},flush=True)
def training():
    fr=read(HERE/'fit.json');samples=fr['fit']['shards']|fr['validation']['shards'];results=defaultdict(lambda:defaultdict(Counter));used=set()
    for name,digest in samples.items():
        f=HERE/'branches'/name;assert sha(f)==digest;r=read(f);s=name.split('-')[0];t=r['tier'];c=results[s][t];c['maps']+=1
        assert r['geometry'] not in used;used.add(r['geometry']);c['source_policy_successes']+=r['terminal'][0]=='SUCCESS';c['source_policy_steps']+=r['terminal'][5];salv=False;vul=False
        for st in r['states']:
            old=st['actions'][str(st['W9'])]['terminal'][0]=='SUCCESS';win=[];c['forks']+=1
            for ak,h in st['actions'].items():
                success=h['terminal'][0]=='SUCCESS';win.append(success);c['forced_branches']+=1;c['forced_tail_steps']+=len(h['actions'])//2;c['forced_B']+=success;c['forced_'+h['terminal'][0]]+=1
            a=not old and any(win);b=old and not all(win);c['rescue_forks']+=a;c['vulnerable_forks']+=b;salv|=a;vul|=b
        c['maps_with_rescue_fork']+=salv;c['maps_with_vulnerable_fork']+=vul;c['maps_with_fork']+=bool(r['states'])
    put(HERE/'terminal-opportunities.json',results)
if __name__=='__main__':
    if sys.argv[1]=='training':training()
    else:held()
