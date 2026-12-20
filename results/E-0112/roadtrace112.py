"""Audit parent and endpoint courses from issued material. A second implementation recomputes map decks and retry RNG."""
from walkproof112 import *
import random
from reissue112 import scalar_hash,paired_read
BASE=X/'checks/issued-roads'/digest(Path(__file__))[:10]
BANDS=['d2','d4','d8','d16','d32','native']
def sources(k):
    root=X/'roads'/(k+'-bank')
    a=read(root/'A/done.json')
    require(a==read(root/'B/done.json') and a['registration']==digest(root/'registration.json'),'bank')
    require((k=='parent')==a['detail']['gate'],'premise')
    require((k=='endpoint')==(root/'STOP').exists(),'do not erase rejection')
    for s in 'AB':require(digest(root/s/'data.z')==a['encoded'],'same input')
    raw=zlib.decompress((root/'A/data.z').read_bytes())
    require(sha(raw)==a['raw'],'data')
    return a,json.loads(raw)
class Issuer:
    def __init__(self,k,pools,bank,seed):
        self.keys={a:[v['task_id']for v in data]for a,data in pools.items()}
        self.draws={};self.rng={j:random.Random(str(seed)+'/'+j) for j in [*pools,'retry']}
        self.weak=set();self.i=0
        if k=='parent':
            self.tasks={r['parent']:r['tasks'] for group in bank['selected'].values() for r in group}
            self.by_family={f:[r['parent']for r in d]for f,d in bank['selected'].items()}
            self.map_rng=random.Random('E103-parents/'+str(seed))
            self.band_rng=random.Random('E103-parents-bands/'+str(seed))
            self.family_deck=[];self.map_decks={};self.band_decks={}
        else:
            self.parents=sum(bank['parents'].values(),[])
            self.pairs=[(p,i)for p in range(len(self.parents))for i in range(5)]
            self.order=random.Random('E103-short-segments/'+str(seed))
            self.native_order=random.Random('E103-whole-roads/'+str(seed))
            self.deck=[];self.whole=[]
    def signature(self):
        z={k:v.getstate()if isinstance(v,random.Random)else v for k,v in vars(self).items()}
        z['rng']={k:v.getstate()for k,v in self.rng.items()};z['weak']=sorted(self.weak)
        return scalar_hash(z)
    def take(self):
        turn=self.i;self.i+=1;pos=turn%10
        if pos==8:
            label=str((turn//10)%5+1)
            if not self.draws.get(label):
                pool=self.keys[label];self.draws[label]=self.rng[label].sample(pool,len(pool))
            return self.draws[label].pop(),label
        if hasattr(self,'parents'):
            if pos<6:
                if not self.deck:self.deck=self.order.sample(self.pairs,len(self.pairs))
                p,b=self.deck.pop()
                return self.parents[p][self.side][b],BANDS[b]
            if not self.whole:self.whole=self.native_order.sample([p['native']for p in self.parents],len(self.parents))
            assigned=self.whole.pop()
        if pos==9 and self.weak:
            t=self.rng['retry'].choice(sorted(self.weak));self.weak.remove(t);return t,'retry'
        if hasattr(self,'parents'):return assigned,'native'
        if not self.family_deck:self.family_deck=self.map_rng.sample(sorted(self.by_family),len(self.by_family))
        fam=self.family_deck.pop()
        if not self.map_decks.get(fam):
            seq=self.by_family[fam];self.map_decks[fam]=self.map_rng.sample(seq,len(seq))
        p=self.map_decks[fam].pop()
        if pos==6:b=(turn//10)%3
        elif pos>=7:b=5
        elif self.adaptive:b=self.levels[p]
        else:
            if not self.band_decks.get(p):self.band_decks[p]=self.band_rng.sample(range(6),6)
            b=self.band_decks[p].pop()
        return self.tasks[p][b],BANDS[b]
def verify_levels(root,q,entry,hit):
    dig,a=[(digest(root/s/entry/'levels.z'),read(root/'sync'/s/(entry+'-select.json'))['hash'])for s in 'AB']
    require(len(set((*dig,*a)))==1,'level receipt')
    data=json.loads(zlib.decompress((root/'A'/entry/'levels.z').read_bytes()))
    table={r['name']:r for r in data['tape']}
    require(len(table)==len(data['tape'])==720,'selection census')
    levels={};wins=0;all_won=0
    for p,t in q.tasks.items():
        flags=[]
        for i in t:
            arena,lengths=hit(i);r=table[arena.row['name']]
            stat=audit(arena,r,lengths)
            flags.append(stat['success']);wins+=stat['success']
        levels[p]=flags.index(0) if 0 in flags else len(flags)-1
        all_won+=int(all(flags))
    require(data['first_unfinished']==levels and data['wins']==wins and data['by_level']==Counter(BANDS[i]for i in levels.values()),'physical selectors')
    q.levels=levels
    return dict(block_input_wins=wins,tape=dig[0],all_won=all_won,bands=data['by_level'])
def roll(k):
    require(k in ('parent','endpoint'),'scope')
    root=X/'roads'/k;plan=read(root/'registration.json')['spec']
    require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'complete')
    init,bank=sources(k);require(plan['material']==init,'material reference')
    if k=='endpoint':require(plan['diagnostic']and not plan['eligible_by_probe'],'state')
    base=curriculum();tables={**base['base'],**base['family'],**bank.get('bank',{})}
    data={a['task_id']:a for maps in tables.values() for a in maps}
    sig=sha(pack(data));cached=collections.OrderedDict();mins={}
    def hit(t):
        if t not in cached:
            if len(cached)>=96:cached.popitem(last=False)
            w=cached[t]=Arena(data[t])
            if t not in mins:
                direct=w.distance();real=w.least(direct)
                require(real==data[t]['feasible_length']and direct==data[t]['shortest'],'distances')
                mins[t]=(direct,real)
        return cached[t],mins[t]
    results={};total=Counter()
    for title,blocks in plan['registered'].items():
        q=Issuer(k,tables,bank,blocks[0]['seed'])
        prefix=b'';cuts={}
        for c in blocks:
            b=c['budget'];tag=title+'-'+str(b)
            r,m,raw=paired_read(root,tag)
            require(raw.startswith(prefix)and m['identity']['tasks']==sig,'data contract')
            sel={}
            if k=='parent':
                sel=verify_levels(root,q,tag,hit);q.adaptive=c['course'].endswith('-frontier')
                require(m['identity']['options']['levels']==sha(pack(q.levels)),'curriculum')
            else:q.side=c['course'].removeprefix('endpoint-')
            draws=Counter();vals=Counter()
            for line in raw[len(prefix):].splitlines():
                group=json.loads(line);tid,band=q.take()
                require((tid,band,q.i)==(group['task'],group['kind'],group['group']),'assignment')
                draws[band]+=1
                arena,lengths=hit(tid);won=0
                for ride in group['rides']:
                    v=audit(arena,ride,lengths)
                    won+=v['success'];vals.update(v)
                require(won==group['wins'],'wins')
                if won!=len(group['rides']):q.weak.add(tid)
            require(q.signature()==r['parts']['queue'],'final queue '+tag)
            total.update(vals);prefix=raw
            cuts[tag]=dict(selector=sel,draws=draws,counts=vals,receipt=r['key'],queue=r['parts']['queue'])
        results[title]=cuts
    record=dict(code=digest(Path(__file__)),distance=digest(X/'lengths112.py'),replay=digest(X/'walkproof112.py'),
       registration=digest(root/'registration.json'),initial_gate=init['detail']['gate'],runs=results,observed=total,
       tasks=len(mins),detours=sum(a!=b for a,b in mins.values()))
    save(BASE/(k+'.json'),record)
    print(name(BASE),k,total,len(mins),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:roll(k)
