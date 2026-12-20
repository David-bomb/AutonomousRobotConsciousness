"""Independent historical archive reconstruction without model training."""
from engine112 import *
import ast,itertools,unittest
from collections import Counter,defaultdict
sys.path.insert(0,str(F))
from frontier_data import register_row,shape
def extract(file,names,ns):
    nodes=[n for n in ast.parse(file.read_text('utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name in names]
    require(set(names)=={n.name for n in nodes},'AST')
    exec(compile(ast.Module(nodes,[]),str(file),'exec'),ns)
def fns():
    ns=dict(course=course,shape=shape,register_row=register_row,require=require,pinned=lambda p:p,
        ACHIEVED=F/'achieved-goals',F=F,random=random,Counter=Counter,defaultdict=defaultdict,read=read,digest=digest)
    extract(F/'endpoint_data.py',('physical','relocate'),ns)
    ns['relocate_functions']=lambda:(ns['relocate'],ns['physical'])
    extract(e(106)/'material106.py',('native_choices','merge','achieved'),ns)
    return ns
def checks():
    import test_review_e103_december16 as suite
    names=['TapeChecks.test_training_command_return_wins_spread_and_acceptance']+['Publication.test_'+n for n in (
        'fault_after_summary_restores_one_event','checkpoint_rewrites_stale_or_absent_progress_at_budget',
        'partial_or_unterminated_last_event_and_malformed_interior','each_interrupted_preparation_logs_once')]
    suite=unittest.TestLoader().loadTestsFromNames(names,suite)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful(),'event audit')
    return names
def audit():
    first=read(F/'native-exposure/through-registered.json')['branches'];curr=read(X/'dependencies.json')['candidates']
    cut=read(F/'native-exposure/snapshot-list.json')['cutoffs']
    native={r['task_id']:r for r in read(F/'family-frontier/train.json')['native']}
    q=fns()
    parts={};stats={}
    for c in cut:
        t=Path(c['summary']).parent.parent.name
        b=first[t]
        with (F/'runs'/t/'groups.jsonl').open('rb') as f:
            raw=b''.join(itertools.islice(f,b['all_groups']))
        require(sha(raw)==b['tape_prefix'],t)
        parts[t]=q['native_choices'](native,(t,map(json.loads,raw.splitlines())))
        stats[t]=dict(eligible=len(parts[t]),native=b['native'],groups=b['all_groups'],commands=b['all_commands'])
    best=q['merge'](parts,{})
    old=read(F/'native-exposure/success-inventory.json')['best']
    require(best==old and len(old)==428,'old selections')
    for t,r in best.items():
        w=course.CourseRide(native[t])
        for a in r['commands']:w.step(int(a))
        require(all(r[k]==v for k,v in w.record().items()),t)
    src=read(F/'achieved-goals/inventory-registration.json')
    file=F/'runs'/src['source']/'groups.jsonl';require(digest(file)==src['tape'],'A26 source')
    goals=q['achieved'](native,lines(file),course)
    require(read(F/'achieved-goals/train.json')==goals['bank'] and read(F/'achieved-goals/sources.json')==goals['sources'],'goal selection')
    require(len(goals['best'])==1865 and sorted(goals['best'])==read(F/'achieved-elite/data-registration.json')['tasks'],'old goals')
    donors=Counter(r['source_branch'] for r in best.values())
    change={}
    for t,b in curr.items():
        hasher=hashlib.sha256();g=0;commands=0
        with (F/'runs'/t/'groups.jsonl').open('rb') as s:
            for line in itertools.islice(s,b['groups']):
                hasher.update(line)
                v=json.loads(line);g+=1
                require(v['group']==g and commands<b['budget'],'budget '+t);commands=v['commands']
        require(hasher.hexdigest()==b['prefix'] and g==b['groups'] and commands==b['commands']>=b['budget'],'prefix '+t)
        if t in first and b['groups']!=first[t]['all_groups']:change[t]=[first[t]['all_groups'],b['groups']]
    return dict(events=checks(),first=stats,win_counts=dict(donors),W28=len(best),sources=len(first),eligible=sum(bool(a) for a in parts.values()),
                A26=len(goals['best']),native=len(native),goal_wins=goals['wins'],selected=sha(pack(best)),labels=sha(pack(goals['best'])),
                through345=len(curr),longer=change,code=digest(Path(__file__)))
if __name__=='__main__':
    data=audit()
    print('ok',save(X/'checks/history.json',data),data['sources'],data['eligible'],len(data['win_counts']),data['W28'],data['A26'])
