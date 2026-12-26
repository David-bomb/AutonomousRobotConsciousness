"""Training records are serialized by terminal time. Recover group identity before computing dispersion."""
from trace112 import *
import trace112
def tracked():
    return X/'checks/course-groups'/digest(Path(__file__))[:10]
def true_stats(rows):
    groups=collections.defaultdict(dict)
    for row in rows:
        a,b=row['grpo_group'],row['grpo_member']
        require(b not in groups[a],'duplicate member')
        groups[a][b]=row
    require(all(set(z)==set(range(4)) and len({r['name'] for r in z.values()})==1 for z in groups.values()),'assignment')
    old=counters(rows)
    chronological=sum(len({r['grpo_group'] for r in rows[i:i+4]})!=1 for i in range(0,len(rows),4))
    ordered=[z[i] for j,z in sorted(groups.items()) for i in range(4)]
    d=counters(ordered)
    checks=collections.Counter()
    for k,z in groups.items():
        values={r['actual_return'] for r in z.values()}
        wins=sum(r['success'] for r in z.values())
        checks.update(mixed=0<wins<4,differing_win_costs=len(values)>1 and wins==4,
                   zero_only=wins==0,single_outcome=len(values)==1,positive=wins>0)
    require(checks['mixed']+checks['differing_win_costs']==d['varied'] and d['groups']==len(groups),'dispersion')
    return dict(**d,labels=checks,wrong_if_contiguous=old['varied'],mixed_ids_if_contiguous=chronological)
def historical():
    table={}
    for i in range(1,13):
        d=V/'A/scratch'/('b%02d'%i)
        source=d/'train.jsonl'
        require(digest(source)==read(d/'train-result.json')['tape_sha256'],'old')
        rows=lines(source);report=true_stats(rows)
        require(report==true_stats(list(reversed(rows))) or abs(report['reward']-true_stats(list(reversed(rows)))['reward'])<1e-8,'sum')
        verified=true_stats(list(reversed(rows)))
        require(all(report[k]==verified[k] for k in ('varied','groups','wins','labels','commands')),'reordering')
        if i==1:
            corrupt=rows[:];corrupt[1]=rows[0]
            try:true_stats(corrupt)
            except ValueError:pass
            else:raise ValueError('bad group accepted')
        table[i]=dict(source=digest(source),report=report)
    save(tracked()/'archived.json',table)
    print(sum(z['report']['varied'] for z in table.values()),sum(z['report']['wrong_if_contiguous'] for z in table.values()))
def main():
    before=destination()/'plans.json'
    require(read(before)['input']==read(U/'A/B00.json'),'registration')
    save(tracked()/'plans.json',before.read_bytes())
    save(tracked()/'registration.json',dict(code=seal_code([Path(__file__),Path(trace112.__file__),e(101)/'alternatives.py']),
         plans=digest(before),group='grpo_group + grpo_member; not terminal adjacency'))
    if sys.argv[1]=='control':historical();return
    with patch.object(trace112,'destination',tracked),patch.object(trace112,'counters',true_stats):
        # Rebind the primitive locally so the original scalar functions cannot re-enter this wrapper.
        position(int(sys.argv[1]))
if __name__=='__main__':main()
