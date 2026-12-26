"""H-08 and H-14. Recompute the issued deck and exact cursor for pooled transfers.
For rate continuations reconstruct the consumed absolute offset on the same side.
"""
from scope112 import *
import courses112 as replay,walkproof112 as dynamics
import collections,copy
BASE=X/'checks/issued-transfers'/digest(Path(__file__))[:10]
def programs(s):
    if 'active'in s:return s['active']
    if 'program'in s:return s['program']
    if 'budgets'in s:return {s['name']:s['budgets']}
    raise ValueError('unknown registration')
def feed(q,v,shift):
    task,kind=q.take()
    require((task,kind,q.i)==(v['task'],v['kind'],v['group']+shift),'assignment '+str(q.i))
    if v['wins']!=len(v['rides']):q.weak.add(task)
def parent(s,q):
    b=X/'online/A11';sp=read(b/'registration.json')['spec']
    require(read(b/'verified.json')['registration']==digest(b/'registration.json'),'R34')
    title=sp['name'];c=sp['budgets'][0]
    require(c['budget']==65536,'initial budget')
    tag=title+'-65536';r,m,before=replay.paired_read(b,tag)
    require(r==s['start'] and m['end']['commands']==s['abs_commands'],'source')
    q.begin(c,None)
    for t in before.splitlines():feed(q,json.loads(t),0)
    require(r['parts']['queue']==q.digest(),'parent RNG')
    extension=replay.paired_read(b,title+'-131072')[2]
    require(extension.startswith(before),'tape')
    return [json.loads(t)for t in extension[len(before):].splitlines()[:16]]
def examine(folder,a,items,atlas,minima,names,maps):
    root=X/folder;spec=read(root/'registration.json')['spec']
    require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'paired')
    q=replay.Independent(maps,dict.fromkeys(t for _,t in maps['retry']),dict(items[0],course='retry-16-groups'))
    continuation=folder=='supply/peak'
    extension=parent(spec,q)if continuation else []
    offset=q.i
    summary={};tape=b'';seen=collections.OrderedDict();totals=collections.Counter();last=0;bad=0;credit=0
    if continuation:require(offset and len(extension)==16,'no shift')
    sequence=[]
    for c in items:
        tag=a+'-'+str(c['budget'])
        sig,z,data=replay.paired_read(root,tag);t=z['identity'];spec1=t['config']
        require(data.startswith(tape)and len(data)>len(tape)and t['tasks']in atlas,'input '+tag)
        require(t['budget']==c['budget']and all(c[k]==spec1[k]for k in ('seed','course','group','starts_per_batch','learning_rate')),'registered inputs')
        require(c['group']==4 and c['starts_per_batch']==16 and c['selection_file']=='uniform-diagnostic.json','pooled')
        shift=t['options'].get('absolute_group_offset',0);require(offset==shift,'wrong shift')
        if continuation:require(c['total']==c['budget']+spec['abs_commands'],'absolute budget')
        rows=atlas[t['tasks']];q.begin(c,None);counts=collections.Counter();batch=[];spent=0
        for line in data[len(tape):].splitlines():
            v=json.loads(line);feed(q,v,offset);tid=v['task'];sequence.append((tid,v['kind']))
            if tid not in seen:
                require(dynamics.geometry(rows[tid])==names[tid],'identity')
                if len(seen)==64:seen.popitem(last=False)
                seen[tid]=dynamics.Arena(rows[tid])
            for trip in v['rides']:counts.update(dynamics.audit(seen[tid],trip,minima[tid]))
            if continuation and v['group']<=16:require(v['rides']==extension[v['group']-1]['rides'],'R34 prefix')
            require(len(v['rides'])==4 and v['accepted']and v['commands']==counts['steps']+last,'actual commands')
            batch.append(v)
            flush=len(batch)==16 or v['commands']>=c['budget']
            require(v['pending']==(0 if flush else 4*len(batch)),'pending')
            if flush:
                require(v['applied']==2*len(batch)and len(v['norms'])==v['applied'],'updates')
                if not any(v['adv']) and any(v['norms']):
                    require(any(any(t['adv'])for t in batch),'gradient without advantage in pooled GRPO')
                    credit+=1
                batch=[]
            else:require(not v['applied'],'early update')
            spent+=v['applied']
        last+=counts['steps'];totals.update(counts)
        require(not batch and last==z['end']['commands']and z['end']['updates']==2*(q.i-shift),'totals')
        clone=copy.deepcopy(q)
        if continuation:clone.local_shift=offset;clone.i-=offset
        require(clone.digest()==sig['parts']['queue'],'final queue '+tag)
        summary[tag]=dict(receipt=sig['key'],queue=clone.digest(),local=q.i-shift,absolute=q.i,
                commands=last,total_commands=last+(spec['abs_commands']if continuation else 0),updates=spent)
        tape=data
    evidence=dict(registration=digest(root/'registration.json'),initial_offset=offset,comparison_first16=bool(extension),
        measured=totals,points=summary,attribution_last_zero_previous_gradient=credit,sequence=sha(pack(sequence)))
    save(BASE/folder/(a+'.json'),evidence)
    return evidence
def run(args):
    maps=replay.curriculum();atlas,minima=dynamics.materials();names=read(dynamics.CHECK/'ids.json')
    for folder in args:
        require(folder in ('supply/rates','supply/peak')or folder.startswith(('providers/','online/','nominal-effect/online/','students/')),'scope')
        x=X/folder;spec=read(x/'registration.json')['spec']
        reports={};n=collections.Counter();p=0
        for a,items in programs(spec).items():
            evidence=examine(folder,a,items,atlas,minima,names,maps)
            reports[a]=sha(pack(evidence));n.update(evidence['measured']);p+=evidence['attribution_last_zero_previous_gradient']
        result=dict(files=reports,measured=n,last_zero_previous_signal=p,check=digest(Path(__file__)),
                    sources=[digest(Path(m.__file__)) for m in (replay,dynamics)])
        f=BASE/folder/'verified.json'
        save(f,result);print(name(f),n['steps'],n['rides'],p,flush=True)
if __name__=='__main__':run(sys.argv[1:])
