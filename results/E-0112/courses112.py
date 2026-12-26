"""Independent check of curriculum choices that use B12 labels, ordered orientations, parent families or linked pairs."""
from walkproof112 import *
import random
from reissue112 import scalar_hash,paired_read
BASE=X/'checks/issued-courses'/digest(Path(__file__))[:10]
BANDS=('d2','d4','d8','d16','d32','native')
def by_key(items,group):
    out={}
    for t in items:out.setdefault(group[t],[]).append(t)
    return out
class Independent:
    def __init__(self,maps,labels,c):
        data={**maps['base'],**maps['family']};seed=c['seed'];typ=c['course']
        self.keys={a:[v['task_id']for v in group]for a,group in data.items()}
        self.rng={j:random.Random(str(seed)+'/'+j)for j in [*data,'retry']};self.weak=set();self.draws={};self.i=0
        if typ.startswith('linked-'):
            self.pairs=maps['extra']['linked']['pairs'];self.shuffle=random.Random('E103-linked-order/'+str(seed))
            self.core=[];self.packs=[]
        elif typ.startswith('family-'):
            self.index={}
            for level in BANDS:
                names={v['task_id']:v['family']for v in data[level]}
                self.index[level]=by_key(self.keys[level],names)
            self.families=sorted(self.index['native']);self.randomizer=random.Random('E103-frontier/'+str(seed))
            self.decks={};self.family_decks={}
        else:
            require(typ.startswith('retry-'),'unsupported')
            self.family={v['task_id']:v['family']for band in BANDS for v in data[band]if v['task_id']in labels}
            require(len(self.family)==720,'label size')
            self.decks={};self.family_decks={};self.decision=None;self.rng_select=random.Random('E103-greedy-retry/'+str(seed))
            self.choices={'background':by_key(sorted(self.family),self.family)}
            if typ=='retry-rotate':
                self.index=maps['extra']['rotation-index'];self.orientation_decks={};self.rotation_rng=random.Random('E103-rotation/'+str(seed))
    def digest(self):
        z={k:v.getstate()if isinstance(v,random.Random)else v for k,v in vars(self).items()}
        z['rng']={k:v.getstate()for k,v in self.rng.items()};z['weak']=sorted(self.weak)
        return scalar_hash(z)
    def begin(self,c,v):
        typ=c['course']
        if typ.startswith('family-'):
            self.variant=typ;self.width=c['per_family'];self.level=c['level']
        elif typ.startswith('linked-'):self.continuous=typ=='linked-continuous'
        else:
            sig=sha(pack([c['budget'],c['seed'],v if v else []]))if v or typ in ('retry-uniform','retry-greedy')else 'uniform-diagnostic'
            if sig==self.decision:return
            self.decision=sig
            self.variant='retry-greedy' if typ in ('retry-retention','retry-anchor-005','retry-anchor-020')else typ
            new={'targeted':v['eligible']if v else []}
            if typ=='retry-retention':
                require(v['old'],'retention')
                retain=sorted(set(v['old'])-set(v['lost']))
                new.update({'lost-review':v['lost']or v['old'],'retained-review':retain or v['old']})
            for k,ids in new.items():
                self.decks={slot:values for slot,values in self.decks.items()if slot[0]!=k}
                self.family_decks.pop(k,None)
                self.choices[k]=by_key(ids,self.family)
    def draw(self,label,group,width=0):
        fresh=hasattr(self,'randomizer')
        rng=self.randomizer if fresh else self.rng_select
        if not self.family_decks.get(label):
            pool=self.families if fresh else sorted(group)
            self.family_decks[label]=rng.sample(pool,len(pool))
        fam=self.family_decks[label].pop()
        key=(label,fam,width)if fresh else (label,fam)
        if not self.decks.get(key):
            items=group[fam][:width]if fresh else group[fam]
            self.decks[key]=rng.sample(items,len(items))
        t=self.decks[key].pop()
        if label=='background'and hasattr(self,'rotation_rng'):
            if not self.orientation_decks.get(t):self.orientation_decks[t]=self.rotation_rng.sample(self.index[t],8)
            return self.orientation_decks[t].pop(),'rotated'
        return t,label
    def take(self):
        turn=self.i;self.i+=1;pos=turn%10
        if pos==9 and self.weak:
            t=self.rng['retry'].choice(sorted(self.weak));self.weak.remove(t);return t,'retry'
        if pos==8 or pos==9 and hasattr(self,'pairs'):
            label=str((turn//10)%5+1)
            if not self.draws.get(label):
                pool=self.keys[label];self.draws[label]=self.rng[label].sample(pool,len(pool))
            return self.draws[label].pop(),label
        if hasattr(self,'pairs'):
            if not self.core:
                if not self.packs:
                    for m in self.pairs.values():
                        for v in m.values():
                            arr=self.shuffle.sample(v,len(v))
                            self.packs.extend((arr[i],arr[i+1])for i in range(0,len(v),2))
                    self.shuffle.shuffle(self.packs)
                a,b=self.packs.pop()
                c,d=(a,b)if self.continuous else (b,a)
                self.core=list(reversed([(a['inner'],'inner'),(c['outer'],'outer'),(b['inner'],'inner'),(d['outer'],'outer')]))
            return self.core.pop()
        if hasattr(self,'randomizer'):
            if pos==7:label,width='native',96
            elif self.variant=='family-fixed':label,width=self.randomizer.choice(BANDS),96
            else:
                level=self.randomizer.randrange(self.level) if self.level and pos in (0,4) else self.level
                label,width=BANDS[level],self.width
            return self.draw(label,self.index[label],width)
        label='background'
        if 'lost-review'in self.choices and pos in (3,4,5):label='retained-review'if pos==5 else 'lost-review'
        elif pos<6 and self.variant=='retry-greedy' and self.choices['targeted']:label='targeted'
        return self.draw(label,self.choices[label])
def actual_selector(root,tag,labels,previous,solved):
    known={t for t,v in labels.items()if v=='greedy_success'}
    failed=set(labels)-(previous if previous is not None else known)
    reached={t for t,v in labels.items()if v in ('sample_025','only_050')}|solved
    expected=dict(eligible=sorted(reached&failed),old=sorted(known),lost=sorted(known&failed),n_fail=len(failed))
    require(all(read(root/s/'selection'/(tag+'.json'))==expected for s in 'AB'),'learned choices')
    return expected
def assess(root,tag,lookup,ids):
    a,b=[(root/s/'calibration'/(tag+'.z')).read_bytes()for s in 'AB']
    require(a==b and all(read(root/'sync'/s/(tag+'-screen.json'))['actions']==sha(a)for s in 'AB'),'calibration')
    v=json.loads(zlib.decompress(a))
    require(len(v)==720 and {r['name']for r in v}==set(lookup),'cohort')
    known=set()
    for r in v:
        t,task=lookup[r['name']]
        if audit(Arena(task),r,ids[t])['success']:known.add(t)
    return known
def run(kind,partial):
    require(kind in ('head','first','siblings'),'scope')
    root=X/kind;spec=read(root/'registration.json')['spec']
    if not partial:require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'end')
    maps=curriculum();tables,ids=materials()
    data={a['task_id']:a for v in {**maps['base'],**maps['family']}.values()for a in v}
    if kind=='head':labels=dict.fromkeys([t for band,t in maps['retry']])
    else:
        f=X/'calibration';receipt=read(f/'verified.json')
        require(all(digest(f/s/'data.z')==receipt['encoded']for s in 'AB'),'own labels')
        labels=json.loads(zlib.decompress((f/'A/data.z').read_bytes()))
    lookup={data[t]['name']:(t,data[t])for t in labels}
    require(len(lookup)==720,'precondition')
    summary={};stats=Counter()
    for a,items in spec['programs'].items():
        if not items[0].get('course','').startswith(('family-','retry-','linked-')):continue
        if partial and not all((root/s/'reads'/(a+'.json')).is_file()for s in 'AB'):continue
        saved=BASE/kind/(a+'.json')
        if not saved.exists():
            q=Independent(maps,labels,items[0]);points={}
            previous=None;solved=set();prefix=b''
            for pos,c in enumerate(items):
                tag=a+'-'+str(c['budget']);sig,m,raw=paired_read(root,tag)
                require(m['identity']['config']==c and m['identity']['tasks']in tables and raw.startswith(prefix),'cfg')
                adaptive=c.get('selection_file') and c['selection_file']!='uniform-diagnostic.json'
                sel=actual_selector(root,tag,labels,previous,solved)if adaptive else None
                require(m['identity']['options']['selection']==sha(pack(sel)),'decision stamp')
                q.begin(c,sel);draws=Counter()
                for line in raw[len(prefix):].splitlines():
                    t,k=q.take();r=json.loads(line)
                    require((t,k,q.i)==(r['task'],r['kind'],r['group']),'assignment '+tag+' '+str(q.i))
                    require(r['wins']==sum(x['success']for x in r['rides']),'wins')
                    if r['wins']!=len(r['rides']):q.weak.add(t)
                    if r['wins']and t in labels:solved.add(t)
                    draws[k]+=1
                require(sig['parts']['queue']==q.digest(),'queue '+tag)
                if adaptive and pos+1<len(items):previous=assess(root,tag,lookup,ids)
                else:previous=None
                points[tag]=dict(receipt=sig['key'],queue=sig['parts']['queue'],counts=draws,old=len(sel['old'])if sel else None,
                    eligible=len(sel['eligible'])if sel else None,lost=len(sel['lost'])if sel else None,after=len(previous)if previous is not None else None)
                prefix=raw
            save(saved,points)
        points=read(saved)
        require(len(points)==len(items)and all(read(root/'sync'/s/(t+'.json'))['key']==v['receipt']for t,v in points.items()for s in 'AB'),'seal')
        summary[a]=digest(saved)
        stats.update(branches=1,blocks=len(points),groups=sum(sum(v['counts'].values())for v in points.values()),
                     cycles=sum(v['after']is not None for v in points.values()))
    if not partial:require(stats['branches']=={'head':5,'first':9,'siblings':3}[kind],'completeness')
    result=dict(script=digest(Path(__file__)),reg=digest(root/'registration.json'),data=summary,stats=stats)
    if not partial:save(BASE/kind/'verified.json',result)
    print(name(BASE),kind,dict(stats),flush=True)
if __name__=='__main__':run(sys.argv[1],'partial'in sys.argv)
