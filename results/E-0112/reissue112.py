"""H-14. Independent CPU replay of the actual data selector, with both historical and actual feedback. No model import."""
from proofsources112 import *
import random,math
from collections import Counter
ROOT=X/'checks/issued-pools'/digest(Path(__file__))[:10]
MODE={'service-bridge':(('4','5'),('inline','turn1','turn2','turn3','two')),
      'obstacle-bridge':(('6','short'),('detour4','detour8','detour16','detour24'))}
def scalar_hash(x):
    h=hashlib.sha256()
    def put(z):
        if type(z) in (tuple,list,dict):
            h.update(f'{type(z).__name__}:{len(z)}['.encode())
            if type(z)==dict:
                for k in sorted(z,key=repr):put(k);put(z[k])
            else:
                for k in z:put(k)
            h.update(b']')
        else:
            require(type(z)in(int,str,bool,float,type(None)),'queue type')
            h.update(json.dumps(z,ensure_ascii=True,allow_nan=False).encode()+b';')
    put(x)
    return h.hexdigest()
class Repeat:
    def __init__(self,c,base,extra):
        typ=c.get('course')
        require(typ in (*MODE,None,'leader-transfer','eight-starts','temperature-050'),'queue kind')
        p=base|extra[typ]if typ in MODE else base
        self.rows={v['task_id']:v for vs in p.values() for v in vs}
        self.keys={a:[v['task_id']for v in vs] for a,vs in p.items()}
        self.r={a:random.Random(str(c['seed'])+'/'+a)for a in [*p,'retry']}
        self.special,self.levels=MODE.get(typ,((),()))
        self.decks={};self.no_win=set();self.n=0;self.recent=[];self.level=0;self.presented=0
        self.rng_calls=Counter();self.pool_draws=Counter()
    def issue(self):
        slot=('1','2','3','4','5','6','short','6','short','retry')[self.n%10];self.n+=1
        if slot=='retry':
            if self.no_win:
                self.rng_calls[slot]+=1
                t=self.r[slot].choice(sorted(self.no_win))
                self.no_win.remove(t);self.pool_draws[slot]+=1
                return t,slot
            slot='short'
        elif slot in self.special:
            self.presented+=1
            if self.presented%5:
                index=self.level-int(self.presented%4==0 and self.level>0)
                slot=self.levels[index]
        self.pool_draws[slot]+=1
        if not self.decks.get(slot):
            self.rng_calls[slot]+=1
            self.decks[slot]=self.r[slot].sample(self.keys[slot],len(self.keys[slot]))
        return self.decks[slot].pop(),slot
    def feedback(self,r):
        if r['wins']!=len(r['rides']):self.no_win.add(r['task'])
        if self.levels and r['kind']==self.levels[self.level]:
            self.recent=(self.recent+[r['wins']/len(r['rides'])])[-8:]
            if len(self.recent)==8:
                m=sum(self.recent)/8
                j=min(len(self.levels)-1,max(0,self.level+int(m>=.7)-int(m<=.2)))
                if j!=self.level:self.level=j;self.recent=[]
    def signature(self):
        a=dict(keys=self.keys,rng={k:v.getstate()for k,v in self.r.items()},weak=sorted(self.no_win),draws=self.decks,i=self.n)
        if self.special:a.update(level=self.level,recent=self.recent,presented=self.presented)
        return scalar_hash(a)
def paired_read(folder,tag):
    """Match only the authoritative semantic digest and payloads. Validate actual deserialization separately via receipts112."""
    def lane(arm):
        sync=read(folder/'sync'/arm/(tag+'.json'))
        d=folder/arm/tag;contract=read(d/'contract.json');ok=[]
        require(contract['registration']==digest(folder/'registration.json')and contract['branch']==tag,'contract')
        for p in d.glob('gen-*'):
            if not (p/'COMMIT').is_file():continue
            try:
                if digest(p/'receipt.json')!=(p/'COMMIT').read_text('ascii'):continue
                m=read(p/'receipt.json')
                if m['identity']!=contract or m['semantic']!=sha(pack({k:v for k,v in m.items()if k not in ('state','semantic')})):continue
                if sync!=dict(key=m['semantic'],**{k:m[k]for k in ('parts','weights','tape','extra')}):continue
                if not all(digest(p/f)==m[k]for k,f in [('extra','extra.json'),('tape','tape.bin'),('state','state.pt')]):continue
                ok.append((sync,m,zlib.decompress((p/'tape.bin').read_bytes())))
            except (OSError,ValueError,TypeError,KeyError,zlib.error):continue
        require(len(ok)==1,'ambiguous generation '+tag)
        return ok[0]
    a=lane('A');b=lane('B')
    require(a[0]==b[0] and a[1]['end']==b[1]['end'] and a[2]==b[2],'arm discrepancy')
    return a
def picker(title,idx,case,base,layout,retired,added,control):
    rec=idx[title];cfg=rec['contracts'][-1][-1];old=oldtape(title,idx)
    pre,now=(Repeat(cfg,src,layout['extra'])for src in (base,layout['base']))
    old_samples,vanished,aliases=Counter(),[],[]
    first=None
    for i,r in enumerate(old,1):
        a=pre.issue()
        require(a==(r['task'],r['kind'])and r['group']==i,'old issue')
        old_samples[a[1]]+=1
        if a[0]not in now.rows:vanished.append(i)
        elif now.rows[a[0]]!=pre.rows[a[0]]:aliases.append(i)
        if not first:
            b=now.issue()
            if b!=a:first=dict(group=i,old=a[0],new=b[0],original_pool=a[1],current_pool=b[1])
            else:now.feedback(r)
        pre.feedback(r)
    require(first==case['first']and vanished==[v['group']for v in case['missing']]and aliases==[v['group']for v in case['aliases']],'historical cases '+title)
    summary=dict(physical_hash=rec['prefix'],old_draws=old_samples,old_calls=pre.rng_calls,old_keys=sha(pack(pre.keys)),old_Q=pre.signature(),
        new_keys=sha(pack(now.keys)),first_if_same_feedback=first,removed=vanished,aliases=aliases,old_groups=len(old))
    if control:return summary
    folder=X/'first'if rec['early']else X/'providers'/cfg['origin']
    reg=read(folder/'registration.json')['spec']
    program=reg['programs'if rec['early']else 'program'][title]
    now=Repeat(cfg,layout['base'],layout['extra']);summary['cuts']={}
    prefix=b'';prev=None;u=0;g=0;cmd=0
    for block in program:
        budget=block['budget'];tag=title+'-'+str(budget)
        sig,m,tape=paired_read(folder,tag)
        t=m['identity']
        require(t['budget']==budget and t['width']==cfg['group'] and t['seed']==cfg['seed']and t['tasks']==sha(pack(now.rows)),'data')
        require(t['prefix']==sha(prefix)and tape.startswith(prefix)and (prev is None or t['parent']==prev),'cumulative')
        for line in tape[len(prefix):].splitlines():
            r=json.loads(line);g+=1
            require(cmd<budget and now.issue()==(r['task'],r['kind'])and g==r['group'],'replay '+tag)
            require(r['task']not in retired and len(r['rides'])==cfg['group'],'retired or width')
            require(sum(z['success']for z in r['rides'])==r['wins'],'wins')
            cmd+=sum(z['steps']for z in r['rides']);u+=r['applied']
            require(r['commands']==cmd and r['updates']==u,'absolute count')
            require(all(math.isfinite(z)for z in r['adv'])and len(r['adv'])==cfg['group']*r['accepted'],'accepted')
            now.feedback(r)
        require(now.signature()==sig['parts']['queue'],'final queue '+tag)
        require(cmd>=budget and r['pending']==0 and (m['end']['commands'],m['end']['updates'],m['end']['groups'])==(cmd,u,g),'budget')
        summary['cuts'][budget]=dict(queue=sig['parts']['queue'],semantic=sig['key'],groups=g,updates=u,commands=cmd)
        prefix=tape;prev=sig['key']
    require(budget==rec['cutoff'],'missing final')
    cur=[json.loads(line)for line in prefix.splitlines()]
    diff=[i for i,(l,r)in enumerate(zip(old,cur))if (l['task'],l['kind'])!=(r['task'],r['kind'])]
    new=[i for i,r in enumerate(cur)if r['task']in added]
    pos=first['group']-1
    summary.update(current_groups=g,calls=now.rng_calls,draws=now.pool_draws,common=min(g,len(old)),differences=len(diff),
        first_actual=attribution(cur,diff[0])if diff else None,control_position=attribution(cur,pos)if pos<g else None,
        first_matches=bool(diff and diff[0]==pos and cur[pos]['task']==first['new']and cur[pos]['kind']==first['current_pool']),
        current_at_removed=[attribution(cur,i-1)if i<=g else None for i in vanished],
        first_added=attribution(cur,new[0])if new else None,added_stats=measured([cur[i]for i in new]),
        aliases_drawn=[i+1 for i,r in enumerate(cur)if r['task']in pre.rows and pre.rows[r['task']]!=now.rows[r['task']]])
    return summary
def audit(stage):
    index=read(X/'resolved.json')['registrations'];data=read(COHORT/'cases.json')
    require(len(data)==79 and digest(COHORT/'cases.json')==read(COHORT/'verified.json')['data'],'pool cohort')
    control=stage=='control';require(stage in ('control','first','providers','total'),'stage')
    base=read(F/'train-pools.json');old,new=pools()
    layout=json.loads(zlib.decompress((X/'layout/A/data.z').read_bytes()))
    titles=[a for a in data if stage in ('control','total')or index[a]['early']==(stage=='first')]
    require(len(titles)==dict(first=71,providers=8,total=79,control=79)[stage],'partition')
    stats=Counter();names={}
    for title in titles:
        res=picker(title,index,data[title],base,layout,old,new,control)
        names[title]=save(ROOT/('control'if control else 'actual')/(title+'.json'),res)
        stats.update(branches=1,removed=len(res['removed']),aliases=len(res['aliases']),old_groups=res['old_groups'])
        if not control:
            v=res['first_actual']or{};a=res['added_stats']
            stats.update(cuts=len(res['cuts']),groups=res['current_groups'],differences=res['differences'],common=res['common'],
                first_matching_control=res['first_matches'],first_accepted=int(bool(v.get('accepted'))),
                first_nonzero=int(bool(v.get('nonzero_advantage'))),first_live=int(bool(v.get('gradient_at_flush'))),
                added=a.get('groups',0),added_accepted=a.get('accepted',0),added_nonzero=a.get('nonzero_advantage',0),aliases_drawn=len(res['aliases_drawn']))
    save(ROOT/(stage+'.json'),dict(script=digest(Path(__file__)),index=digest(X/'resolved.json'),cohort=digest(COHORT/'cases.json'),reports=names,
        stats=stats,scope='Observed queue RNG, cards and accepts. Gradient is for flush; no claim on counterfactual per-card effects.'))
    print(name(ROOT),stage,dict(stats))
if __name__=='__main__':audit(sys.argv[1])
