"""Verify all 30 leader-, suffix- and rollout-derived sources and all their consumed boundaries.
Independent implementation of the task decks. The data source is the registered arm itself.
"""
from scope112 import *
import collections,random
from unittest.mock import patch
import quota112 as quota,outlets112 as o,walkproof112 as phy,reissue112 as issued
HERE=Path(__file__);OUT=X/'checks/supply-issue'/digest(HERE)[:10]
def draw(options,decks,key,g):
    if not decks.get(key):decks[key]=g.sample(options,len(options))
    return decks[key].pop()
class Deck:
    def __init__(self,mode,seed,m,a):
        suffix=mode=='suffix'
        panels=m['family'] if suffix else {**m['base'],**m['family'],**{'goal-'+k:rows for k,rows in a['goals'].items()}}
        self.keys={k:[r['task_id']for r in items]for k,items in panels.items()}
        self.rng={k:random.Random(f'{seed}/{k}')for k in [*panels,'retry']}
        self.i=0;self.weak=set();self.draws={};self.families={};self.strata={}
        native=panels['native']
        if suffix:
            self.level={};self.last=self.retry_task=None;self.maps={}
            self.bands=tuple(a['eligible'])+(0,)
            self.order=random.Random('E103/native-suffix/'+str(seed))
            for r in native:
                t=r['task_id'];self.strata.setdefault('won'if t in a['best']else'unwon',{}).setdefault(r['family'],[]).append(t)
        else:
            self.members={};self.order=random.Random('E103-family28/'+str(seed))
            wanted={t for t,v in a['labs']['labels'].items()if v['kind']=='recoverable'}
            require(len(wanted)==a['labs']['recoverable']>=40 and a['labs']['families']>=4,'recoverability')
            for k,rows in [('all-native',native),('recoverable',[v for v in native if v['task_id']in wanted])]+[(k,v)for k,v in panels.items()if k.startswith('goal-')]:
                self.strata[k]={}
                for v in rows:self.strata[k].setdefault(v['family'],[]).append(v['task_id'])
    def start(self,mode,c):
        if mode=='suffix':self.reverse=c['course']=='native-reverse-prefix'
        else:self.front=mode=='rollouts'or c['course']=='leader-native-frontier'
    def member(self,k):
        f=draw(sorted(self.strata[k]),self.families,k,self.order)
        contents=self.maps if hasattr(self,'maps')else self.members
        return draw(sorted(self.strata[k][f]),contents,(k,f),self.order)
    def take(self):
        round_,s=divmod(self.i,10);self.i+=1
        if hasattr(self,'bands'):
            self.last=None
            if s<6:
                self.last=self.member('won');n=self.bands[self.level.get(self.last,0)]if self.reverse else 0
                return self.last,'reverse-'+str(n)if self.reverse else'full-control',n
            if s==6:return self.member('won'),'native-review',0
            if s<9:
                self.retry_task=self.member('unwon')
                return self.retry_task,'native-archive-failure',0
            return self.retry_task,'repeat-native-archive-failure',0
        if s==8:
            k=str(round_%5+1)
            return draw(self.keys[k],self.draws,k,self.rng[k]),k,0
        if s==9 and self.weak:
            t=self.rng['retry'].choice(sorted(self.weak));self.weak.remove(t)
            return t,'retry',0
        k='recoverable'if s<4 and self.front else ('goal-d'+str((8,16,32)[(2*round_+s-6)%3]) if 6<=s<=7 else'all-native')
        return self.member(k),k,0
    def accept(self,t,w,n):
        if getattr(self,'reverse',False)and self.last is not None:
            self.level[t]=max(0,min(len(self.bands)-1,self.level.get(t,0)+(w==n)-(w==0)))
        if w<n:self.weak.add(t)
    def fingerprint(self):
        d={**vars(self),'weak':sorted(self.weak),'rng':{k:r.getstate()for k,r in self.rng.items()},'order':self.order.getstate()}
        return o.fingerprint(d)
def material(k,historical):
    if historical:return o.ingredients(k)
    with patch.object(o,'FRESH',quota.TARGET):
        l,r=[o.ingredients(k,s) for s in 'AB']
    require(l==r,'training inputs differ')
    return l
def setup_rows(k,m,a):
    if k=='suffix':return {r['task_id']:r for r in m['family']['native']}
    return {r['task_id']:r for d in [m['base'],m['family'],a['goals']]for items in d.values()for r in items}
def check():
    o.cpu_only();stuff={};assertions={}
    for k in ('leaders','rollouts','suffix'):
        m,a=material(k,False);codes=set();n=0
        for seq in o.series(k).values():
            c=seq[0];key=c['course'],c['seed']
            if key in codes:continue
            codes.add(key)
            x=Deck(k,c['seed'],m,a);q,rows,ns=o.selection(k,c,m,a)
            require(setup_rows(k,m,a)==rows,'task table')
            x.start(k,c);o.open_block(q,k,c)
            for j in range(1379):
                w=(j//3)%3*c['group']//2
                tid,entry,z=x.take()
                require(q.next()==(tid,entry),'selector')
                if ns:
                    require((tid,z)==ns['selected'].get(),'length')
                    q.observe_group(entry,w,c['group'])
                x.accept(tid,w,c['group'])
                if w<c['group']:q.weak.add(tid)
                if j in (0,1,9,10,99,1378):require(x.fingerprint()==o.fingerprint(o.qstate(q)),'end state')
                n+=1
        stuff[k]=dict(types=len(codes),visits=n,assets=o.config_inputs(m,a))
    q,rows,ns=o.selection('suffix',c,m,a)
    def replace(learner,paths,advs,method):
        require(all(len(path)>0 and all(v[0]=='fresh' for v in path) for path in paths),'teacher entered update')
        return sum(map(len,paths))
    ns['fit_pooled']=replace
    # Use fresh and earlier segments of verified successful training routes only.
    for lo in ('lowest','highest','32'):
        ids=sorted(a['best'],key=lambda t:(len(a['best'][t]['commands']),t))
        tid=ids[0]if lo=='lowest'else ids[-1]if lo=='highest'else min(ids,key=lambda t:abs(len(a['best'][t]['commands'])-32))
        text=a['best'][tid]['commands']
        for left in (0,8,16,32,len(text),len(text)+1):
            prefix=text[:max(len(text)-left,0)]if left else''
            def observe(learner,row,g):
                trip=o.course.CourseRide(row)
                records=[]
                for i,v in enumerate(text[len(prefix):]):
                    end=trip.step(int(v))[1];records.append(('fresh',int(v)))
                    require(end==(i+1==len(text)-len(prefix)),'forced prefix')
                return [records],[trip.record()]
            ns['original_collect']=observe
            paths,data=ns['collect'](None,rows[tid],1,prefix)
            size=ns['fit'](None,paths,[1.0],'grpo')
            require(data[0]['commands']==text and len(paths[0])==len(text) and size==len(text)-len(prefix),'separate budgets')
            assertions[lo+'-'+str(left)]=[len(text),len(prefix),size]
    save(OUT/'control.json',dict(sources={name(p):digest(p)for p in (HERE,Path(o.__file__),Path(quota.__file__),F/'native_suffix_course.py',F/'leader_family.py')},
        order=stuff,inputs=assertions))
    print(name(OUT),stuff,assertions)
def old_tape(title,reference):
    body=[];h=hashlib.sha256()
    with (F/'runs'/title/'groups.jsonl').open('rb')as f:
        for _ in range(reference['groups']):
            line=f.readline();body.append(json.loads(line));h.update(line)
    require(h.hexdigest()==reference['prefix'] and body[-1]['commands']==reference['actual'],'historical data')
    return body
def program(k,title,configs,scope,T,m,a,table,known,hist):
    root=o.FEED/k
    if hist:legacy=old_tape(title,scope)
    sch=Deck(k,configs[0]['seed'],m,a);time=0;seen=set();seq=[];results={};sub=collections.defaultdict(collections.Counter)
    levels={};total=collections.Counter();cache=collections.OrderedDict();previous=b'';opt=0
    for c in configs:
        sch.start(k,c);end=c['budget'];n=c['group'];tag=title+'-'+str(end)
        if hist:
            i=sch.i
            while legacy[i]['commands']<end:i+=1
            rows=legacy[sch.i:i+1];pin=None
        else:
            sync,receipt,raw=issued.paired_read(root,tag)
            conf=receipt['identity']
            require(raw.startswith(previous) and conf['prefix']==sha(previous) and conf['tasks']==T and conf['config']==c and conf['seed']==c['seed'],'registration')
            rows=[json.loads(v)for v in raw[len(previous):].splitlines()]
            previous=raw;pin=sync['key']
        require(rows and rows[-1]['commands']>=end and all(r['commands']<end for r in rows[:-1]),'threshold')
        for v in rows:
            t,kind,size=sch.take();seen.add(t)
            require((t,kind,sch.i)==(v['task'],v['kind'],v['group']),'order at '+title+' '+str(sch.i))
            length=len(a['best'][t]['commands'])if size else 0
            prefix=a['best'][t]['commands'][:max(0,length-size)] if size else''
            if t not in cache:
                if len(cache)>=96:cache.popitem(last=False)
                g=phy.Arena(table[t]);cache[t]=g
                if t not in known:
                    d=g.distance();known[t]=d,g.least(d)
            area=cache[t];count=collections.Counter()
            for path in v['rides']:
                require(path['commands'].startswith(prefix) and len(path['commands'])>len(prefix),'inconsistent prefix')
                count.update(phy.audit(area,path,known[t]))
            require(v['wins']==count['success'] and count['rides']==n,'labels')
            sch.accept(t,v['wins'],n)
            time+=count['steps'];require(time==v['commands'],'cost')
            paid=len(prefix)*n;on=int(bool(paid))
            section=dict(groups=1,issued=n,preloaded=paid,chosen=count['steps']-paid,prefilled_groups=on,
                won_with_prefix=count['success']*on,won_alone=count['success']*(1-on),empty_transfer=int(size>0 and not paid))
            total.update(count);total.update(section);sub[kind].update(section)
            require(v['updates']>=opt,'steps')
            opt=v['updates']
            seq.append([t,len(prefix),count['steps'],v['wins'],opt,kind])
            if size:levels[sch.i]=[t,size,length,len(prefix)]
        queue=sch.fingerprint()
        if not hist:require(sync['parts']['queue']==queue and receipt['end']['updates']==opt and receipt['end']['commands']==time,'queue or cost '+tag)
        results[str(end)]=dict(groups=sch.i,tasks=len(seen),updates=opt,counts=dict(total),queue=queue,boundary=pin)
    if hist:require(sch.i==scope['groups'] and opt==scope['updates'],'historic end')
    return dict(cuts=results,selected=sub,positive_levels=len(levels),train=total),seq
def run(k,hist):
    o.cpu_only();pre=read(OUT/'control.json')
    require(all(digest(D/f)==h for f,h in pre['sources'].items()),'source changes')
    m,a=material(k,hist);table=setup_rows(k,m,a);key=sha(pack(table))
    modes=o.series(k);folder=OUT/('archive'if hist else 'actual')/k
    if not hist:
        root=o.FEED/k;reg=read(root/'registration.json')['spec']
        require(read(root/'verified.json')['registration']==digest(root/'registration.json')and reg['inputs']==o.config_inputs(m,a)==pre['order'][k]['assets'],'registration changed')
        require(reg['reference']==modes and reg['kind']==k,'contract');modes=reg['active']
    _,known=phy.materials();edges=read(phy.CHECK/'ids.json')
    known={t:val for t,val in known.items() if t in table and phy.geometry(table[t])==edges[t]}
    scope=read(X/'resolved.json')['registrations']
    totals=collections.Counter();branches={};ordered={};checks={}
    for title,seq in modes.items():
        r,draws=program(k,title,seq,scope[title],key,m,a,table,known,hist)
        branches[title]=save(folder/(title+'.json'),r);ordered[title]=draws
        totals.update(r['train']);print(title,len(draws),r['train']['steps'],r['train']['preloaded'],flush=True)
    if k=='suffix':
        plain,reverse=sorted(ordered)
        require(plain.endswith('no-prefix')and reverse.endswith('reverse-prefix'),'modes')
        allcuts={}
        for stop in [c['budget']for c in modes[plain]]:
            n=min(read(folder/(title+'.json'))['cuts'][str(stop)]['groups']for title in ordered)
            def part(items):
                return dict(steps=sum(r[2]for r in items),forced=4*sum(r[1]for r in items),wins=sum(r[3]for r in items),updates=items[-1][4])
            x=ordered[plain][:n];y=ordered[reverse][:n]
            require([r[0]for r in x]==[r[0]for r in y]and not any(r[1]for r in x),'different map order')
            allcuts[str(stop)]=dict(matched=n,plain=part(x),reverse=part(y))
        checks=dict(ordered=save(folder/'groups.json',ordered),equal_groups=allcuts)
    report=dict(check=digest(HERE),source=digest(OUT/'control.json'),historic=hist,branch=branches,totals=totals,detail=checks)
    save(folder/'verified.json',report)
    print(name(folder),len(branches),dict(totals))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':check()
    else:
        require(mode in ('archive','actual'),'scope')
        for family in sys.argv[2:]:run(family,mode=='archive')
