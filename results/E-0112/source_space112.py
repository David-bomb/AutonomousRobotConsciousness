"""M-15. Count changes to available identifiers within each actual task table, independently of opening one changed deck."""
from scope112 import *
import receipts112 as certified,proofsources112 as legacy
from lengths112 import curriculum,geometry
from unittest.mock import patch
import collections
WHERE=X/'checks/issued-space'/digest(Path(__file__))[:10]
def rows(pool):
    out={}
    for bucket in pool.values():
        for r in bucket:
            key=r['task_id']
            if key in out:require(geometry(out[key])==geometry(r),'ambiguous physics')
            out[key]=r
    return out
def spaces():
    cur=curriculum();now=cur['base'];old=read(F/'train-pools.json');fam=cur['family'];extra=cur['extra']
    require(fam==read(F/'family-frontier/train.json'),'family source')
    for k in ('rotations','service-bridge','obstacle-bridge'):
        original=read(F/('direction-course'if k=='rotations'else k)/'train.json')
        require(all(v==original[t] for t,v in extra[k].items()),'extension drift')
    a=rows(old);b=rows(now);removed=a.keys()-b.keys();added=b.keys()-a.keys()
    grade={}
    for label,more in [('base',{}),('family',fam),('service',extra['service-bridge']),('obstacle',extra['obstacle-bridge']),('rotate',fam)]:
        before,after=rows({**old,**more}),rows({**now,**more})
        if label=='rotate':
            rotate=rows(extra['rotations']);before=rotate|before;after=rotate|after
        cells_before,cells_after=before.keys(),after.keys()
        visible=set(cells_after)
        key=sha(pack(after))
        require(key not in grade,'ambiguous table')
        grade[key]=dict(label=label,old=sha(pack(before)),lost=sorted(cells_before-cells_after),added=sorted(cells_after-cells_before),
         former_false_removal=sorted(removed&cells_after),former_false_addition=sorted(added&cells_before),
         changed_metadata=sorted(t for t in (cells_before&cells_after) if before[t]!=after[t]))
        for t in (cells_before&cells_after):
            if before[t]!=after[t]:require(geometry(before[t])==geometry(after[t]),'same ID different physics')
    hit=next(r for r in grade.values()if r['label']=='family')
    require(len(hit['former_false_removal'])==1 and len(hit['former_false_addition'])==2,'counterexample')
    world=rows(fam)
    evidence={}
    for reason in ('former_false_removal','former_false_addition'):
        for t in hit[reason]:
            require(t in world and t in (a.keys()|b.keys()) and t not in (a.keys()&b.keys()),'invalid example')
            require(geometry(world[t])==geometry((a|b)[t]),'not an alias')
            evidence[t]=dict(issue=reason,family=world[t]['name'],other=(a|b)[t]['name'],physical=geometry(world[t]))
    save(WHERE/'tables.json',dict(cohorts=grade,counterexamples=evidence,code=digest(Path(__file__))))
    return grade
def run(kind,partial):
    require(kind in ('head','first','siblings'),'scope')
    certified.torch.set_num_threads(1)
    grade=spaces()
    tag=legacy.source
    def fixed(base,title,plan,ledger,idx,lost,added):
        cfg=plan['programs'][title];sig=set()
        for c in cfg:
            t=title+'-'+str(c['budget'])
            sig.add(read(base/'A'/t/'contract.json')['tasks'])
        require(len(sig)==1 and next(iter(sig))in grade,'unknown curriculum '+title)
        tasks=next(iter(sig));rule=grade[tasks]
        out=tag(base,title,plan,ledger,idx,set(rule['lost']),set(rule['added']))
        # The supplementary diagnostic preserves attribution by kind and physical assignment.
        tape=certified.checked(base,'A',t)[2]
        ambiguous=set(rule['former_false_addition']+rule['former_false_removal'])
        when={}
        for s in tape.splitlines():
            item=json.loads(s)
            if item['task']in ambiguous:
                when[item['group']]=dict(task=item['task'],kind=item['kind'],accepted=item['accepted'],nonzero=any(item['adv']))
        out.update(universe=tasks,label=rule['label'],aliases_of_changed_buckets=when)
        return out
    with patch.object(legacy,'checked',certified.checked),patch.object(legacy,'source',fixed),patch.object(legacy,'BASE',WHERE):
        legacy.run(kind,partial)
    if not partial:
        spec=read(WHERE/kind/'verified.json')
        values={a:read(WHERE/kind/(a+'.json'))for a in spec['reports']}
        hits={k:v['aliases_of_changed_buckets'] for k,v in values.items() if v['aliases_of_changed_buckets']}
        if kind=='head':
            focus='grpo-g4-grpo-s95002-family-frontier'
            earlier=read(legacy.BASE/kind/(focus+'.json'))
            proof=values[focus]
            require(earlier['first_added']['group']==1911 and earlier['first_added']['task']==hits[focus]['1911']['task']and
                    earlier['first_added']['kind']==hits[focus]['1911']['kind']=='d4'and proof['first_added']is None,'observed false addition')
            require(earlier['registered']==proof['registered'],'changed updates')
        info=dict(code=digest(Path(__file__)),scope=digest(WHERE/'tables.json'),reports=digest(WHERE/kind/'verified.json'),
            stats=spec['stats'],changed_deck_aliases=hits,duplicate_draws=sum(len(v)for v in hits.values()))
        save(WHERE/kind/'scope.json',info)
        print(name(WHERE),kind,info['duplicate_draws'],flush=True)
if __name__=='__main__':run(sys.argv[1],'partial'in sys.argv)
