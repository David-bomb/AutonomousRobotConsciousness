"""H-26. Require the signed diagnostic quota and original statistical criteria at both registrations."""
import scope112
from outlets112 import *
import quota112 as probe,outlets112 as o,safeexec112 as guards
from unittest.mock import patch
ENTRY=Path(__file__)
CASE=X/'checks/suffix-admission'/digest(ENTRY)[:10]
SUITE=probe.TEST/'live.json'
DEST=FEED/'suffix'
def tests(e,ref):
    require(e['calibration']==digest(probe.TARGET/'verified.json') and
            ref['registration']==e['registration']==digest(probe.TARGET/'registration.json'),'bank')
    require(e['refusal']==digest(probe.TEST/'verified.json') and e['original_quota']is False and
            ref['detail']['original_quota'] is False,'original quota')
    counts=e['slices']['all']['counts']
    require(set(counts)=={'0','2','8','16','32'} and counts==ref['detail']['counts'],'counts')
    for b,p in counts.items():
        small=e['slices']['capped']['counts'][b];plus=e['slices']['added']['counts'][b]
        require(p['maps']==80 and min(small['maps'],plus['maps'])>0 and
                set(p)==set(small)==set(plus)and all(p[k]==small[k]+plus[k]for k in p),'partition')
    ok=[n for n in (8,16,32) if counts[str(n)]['mixed']>=8 and counts[str(n)]['greedy']>counts['0']['greedy']]
    require(ok and ok==e['allowed']==e['slices']['all']['passes_thresholds']==ref['detail']['eligible'],'original thresholds')
    return ok
def authorization():
    f=read(SUITE)
    origin=read(FRESH/'registration.json')['spec']
    require((FRESH/'STOP').exists() and not (FRESH/'verified.json').exists(),'missing original failure')
    normal=read(probe.TARGET/'registration.json')['spec']
    require(normal['diagnostic'] and not normal['original_quota_eligible'] and normal['rejection']==f['refusal'],'protocol')
    require(origin['teacher']==pair_input(PARENT25)==normal['teacher'] and origin['source']==normal['source'],'same D25')
    return tests(f,read(probe.TARGET/'verified.json'))
def control():
    cpu_only();bands=authorization();e=read(SUITE)
    failed=[]
    for field in ('calibration','registration','refusal','original_quota','allowed','slices'):
        bad=copy.deepcopy(e)
        if field=='slices':bad[field]['added']['counts']['8']['greedy']+=1
        else:bad[field]=None
        try:tests(bad,read(probe.TARGET/'verified.json'))
        except ValueError:failed.append(field)
    require(len(failed)==6,'guard')
    outcomes={}
    with patch.object(o,'FRESH',probe.TARGET):
        for s in 'AB':
            maps,add=ingredients('suffix',s);require(add['eligible']==bands and set(add['best'])<=set(native_input(maps['family']['native'])),'derived bank')
            report={}
            for key,seq in series('suffix').items():
                q,rows,ns=selection('suffix',seq[0],maps,add)
                open_block(q,'suffix',seq[0]);items=[]
                for i in range(500):
                    tid,tag0=q.next();identity,remaining=ns['selected'].get()
                    require(identity==tid and (remaining in bands or not remaining),'selection')
                    prefix=add['best'][tid]['commands'][:-remaining]if remaining else ''
                    if prefix:require(len(prefix)+remaining==len(add['best'][tid]['commands']),'suffix')
                    items.append([tid,tag0,remaining,len(prefix)])
                    wins=i%5
                    q.observe_group(tag0,wins,4)
                    if wins!=4:q.weak.add(tid)
                report[key]=dict(order=sha(pack(items)),prefilled=sum(i[3]>0 for i in items),queue=fingerprint(qstate(q)))
            outcomes[s]=report
    require(outcomes['A']==outcomes['B'] and sum(v['prefilled']>0 for v in outcomes['A'].values())==1,'one prefixed branch')
    save(CASE/'verified.json',dict(script=digest(ENTRY),evidence=digest(SUITE),bands=bands,rejected=failed,synthetic=outcomes['A']))
    print(name(CASE),failed,bands,outcomes['A'],flush=True)
def issue(arm):
    bands=authorization()
    fixture=CASE/'verified.json';q=read(fixture)
    require(q['script']==digest(ENTRY) and q['evidence']==digest(SUITE) and q['bands']==bands,'fixture')
    extra=[ENTRY,Path(probe.__file__),fixture,SUITE,probe.TARGET/'verified.json',probe.TARGET/'registration.json',
            probe.TEST/'verified.json',FRESH/'STOP',FRESH/'registration.json']
    with guards.install(),patch.object(o,'FRESH',probe.TARGET):
        original=o.paired_register
        def put(root,plan,files):
            require(root==DEST and plan['kind']=='suffix','separate output')
            plan.update(diagnostic=True,quota='balanced 80 from own trajectories. Original family quota failed.',
                   eligibility=dig,original_quota_eligible=False,permitted_bands=bands)
            return original(root,plan,files+extra)
        dig=digest(SUITE)
        with patch.object(o,'paired_register',put):
            if arm=='run':
                prep_reg('suffix');guards.PAIR(ENTRY,DEST,['train'])
            else:
                r=read(DEST/'registration.json')
                require(all(r['source'][name(p)]==digest(p) for p in extra) and
                        r['spec']['eligibility']==dig and r['spec']['permitted_bands']==bands,'wrong inputs')
                work_outlet('suffix',arm)
if __name__=='__main__':
    if sys.argv[1]=='control':control()
    elif sys.argv[1]=='run':issue('run')
    elif sys.argv[1]=='train':issue(sys.argv[2])
    else:raise ValueError('mode')
