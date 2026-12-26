"""M-20. Check every R34 threshold preceding the actual peak donor."""
from scope112 import *
import clockproof112 as legacy
from unittest.mock import patch
import copy
HERE=Path(__file__)
ROOT=X/'checks/peak-cursor'/digest(HERE)[:10]
def prefix(levels):
    # Frozen historical R34 registration, never look for the best point.
    expected=[4096,16384,65536]
    bids=[c['budget']for c in levels]
    require(bids[:3]==expected and bids==sorted(set(bids)),'wrong R34 prefix')
    return levels[:3]
def reconstruct(root,sp,q):
    name_=sp['name'];cursor=sp['ancestor']['key'];previous=b'';proof=[]
    for c in prefix(sp['budgets']):
        cut=c['budget'];tag=name_+'-'+str(cut)
        r,m,tape=legacy.replay.paired_read(root,tag)
        t=m['identity']
        require(t['parent']==cursor and t['budget']==cut and t['unit']=='groups','wrong parent or budget')
        require(tape.startswith(previous)and len(tape)>len(previous),'non-contiguous groups')
        require(t['config']['initial_tensors']==sp['ancestor']['weights'] and all(t['config'][k]==c[k]for k in
            ('seed','course','group','starts_per_batch','method','learning_rate','budget','selection_file')),'wrong config')
        q.begin(c,None)
        for row in tape[len(previous):].splitlines():legacy.feed(q,json.loads(row),0)
        require(q.i==m['end']['groups'] and q.digest()==r['parts']['queue'],'parent cursor')
        cursor=r['key'];previous=tape
        proof.append(dict(tag=tag,end=m['end'],key=cursor,queue=r['parts']['queue'],tape=sha(tape)))
    return r,m,previous,proof
def parent(spec,q):
    root=X/'online/A11';sp=read(root/'registration.json')['spec']
    require(read(root/'verified.json')['registration']==digest(root/'registration.json') and
            sp['label']=='A11' and sp['primary'] and sp['budgets'][3]['budget']==131072,'primary R34')
    r,m,before,proof=reconstruct(root,sp,q)
    require(spec['start']==r and spec['abs_commands']==m['end']['commands'],'peak identity')
    r2,m2,tape=legacy.replay.paired_read(root,sp['name']+'-131072')
    require(m2['identity']['parent']==r['key']and tape.startswith(before)and len(tape)>len(before),'extension parent')
    group=[json.loads(line)for line in tape[len(before):].splitlines()[:16]]
    require(len(group)==16 and [v['group']for v in group]==list(range(q.i+1,q.i+17)),'extension')
    save(ROOT/'peak-parent.json',dict(registration=digest(root/'registration.json'),cursor=q.i,proof=proof,
        continuation=r2['key'],first_16=sha(pack(group))))
    return group
class FixedProbe:
    def __init__(self,source):self.source=source
    def __truediv__(self,item):
        require(item=='online/A11','unexpected old access')
        return self.source
def check():
    maps=legacy.replay.curriculum();summary={}
    for label in ('A00','A01'):
        root=X/'online'/label
        sp=read(root/'registration.json')['spec']
        require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'checked control')
        def new():return legacy.replay.Independent(maps,dict.fromkeys(t for _,t in maps['retry']),dict(sp['budgets'][0],course='retry-16-groups'))
        with patch.object(legacy,'X',FixedProbe(root)):
            try:legacy.parent({},new())
            except ValueError as ex:require(str(ex)=='initial budget','different failure');err=str(ex)
            else:raise ValueError('old check accepted')
        ref=read(X/'resolved.json')['registrations'][sp['name']]['contracts']
        require([c[-1]for c in ref][:3]==sp['budgets'],'historical bounds')
        r,m,tape,proof=reconstruct(root,sp,new())
        known=legacy.BASE/('online/'+label)/(sp['name']+'.json')
        earlier=read(known)
        require(all(earlier['points'][p['tag']]['queue']==p['queue']for p in proof),'independent proof')
        z=sp['budgets']
        errors={}
        for title,items in {'omit':z[1:],'duplicate':z+[z[-1]],'wrong':z[:2]+[dict(z[-1],budget=65537)],
                   'swap':z[::-1],'seed':[dict(z[0],seed=0)]+z[1:]}.items():
            try:reconstruct(root,dict(sp,budgets=items),new())
            except ValueError as ex:errors[title]=str(ex)
            else:raise ValueError('fault accepted '+title)
        try:reconstruct(root,dict(sp,ancestor=dict(sp['ancestor'],key='0'*64)),new())
        except ValueError as ex:errors['parent']=str(ex)
        else:raise ValueError('wrong parent accepted')
        summary[label]=dict(old_refusal=err,receipt=r['key'],proof=proof,prior=digest(known),faults=errors,registration=digest(root/'registration.json'))
    save(ROOT/'verified.json',dict(check=digest(HERE),dependency=digest(Path(legacy.__file__)),probes=summary))
    print(name(ROOT),{k:[p['end']['groups']for p in v['proof']]for k,v in summary.items()})
def real():
    v=read(ROOT/'verified.json')
    require(v['check']==digest(HERE)and v['dependency']==digest(Path(legacy.__file__)),'recheck')
    with patch.object(legacy,'BASE',ROOT),patch.object(legacy,'parent',parent):
        legacy.run(['supply/peak'])
if __name__=='__main__':{'check':check,'run':real}[sys.argv[1]]()
