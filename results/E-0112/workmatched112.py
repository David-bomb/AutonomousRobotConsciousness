"""M-38 with M-41 verified full-passage accounting. No change to the original sampler."""
from scope112 import *
import cutlist112
import workunits112 as units
import matchedlate112 as m
import sealedfreeze112 as seal
import devproof112 as rules
from unittest.mock import patch
from functools import lru_cache
j=m.j
ENTRY=Path(__file__);BASE=X/'checks/controlled-groups'/digest(ENTRY)[:10]
CODE=[ENTRY,units.ENTRY,units.BASE/'verified.json',Path(rules.__file__),seal.HERE,*m.CODE]
def sources():
    ok=read(units.BASE/'verified.json')
    require(digest(units.BASE/'registration.json')==ok['registration'] and len(ok['negative'])==10,'units')
    for f,h in read(units.BASE/'registration.json')['source'].items():require(digest(D/f)==h,'changed exposure inputs')
    require(digest(m.ENTRY)==read(units.refusal.BASE/'verified.json')['original'],'sampler')
def offline(folder,k,reg,parent,point,layout,rule,chosen):
    p=parent[1]['net'];maps=layout['family']['native']
    if k in j.START:
        return j.early_prep(folder,'hist',k,reg,parent,j.source_old(k),rule,strict_parent=False)
    if k=='T46':
        z,t=j.legacy_start(p,maps)
        panel,meta=j.act.live_panel(p,maps,folder/'r45-native')
        with patch.object(j.turns,'wait_peer',lambda *args:None):
            return j.turns.fit_start(folder,'joint',reg,parent,(z,t,panel['head'],meta),rule)
    if k in j.POST:
        mat,delta=j.old_panel(k,p);save(folder/'contrast.json',delta)
        with j.context_fit():
            return j.shape112.carry_shape(folder,'hist',k,reg,parent,mat,rule,chosen,side='fixed_labels',strict=False)
    if k=='U46':return j.teacher(folder,parent,reg,maps)
    require(k=='E50','unknown target '+k)
    panel,meta=j.act.live_panel(p,maps,folder/'rn49-native')
    return j.transition_east(folder,'hist',reg,parent,point('U46'),panel,meta,chosen,j.end_settings())

def train(folder,k,reg,parent,point,layout,rule,chosen,orders):
    j.setup(rule['seed']);before=m.learn.fingerprint(parent[1])
    if 'settings'in rule:
        res,track=m.aligned(folder,reg,k,parent,layout,rule,chosen if k=='R46'else None,orders[k])
    else:
        res,track=offline(folder,k,reg,parent,point,layout,rule,chosen)
        if k=='T46':
            chosen=read(folder/'joint/T46-inputs.json')['units'];require(len(set(chosen))==16,'units')
    require(m.learn.fingerprint(parent[1])==before,'input changed')
    actual=m.primary(k);cost=units.compare(k,actual,res,track,folder)
    if 'settings'in rule:
        def issued(output):
            return [[x['task'],x['kind'],x['applied'],x['pending']] for x in map(json.loads,output[2].splitlines())]
        sequence=issued(actual);require(sequence==issued(res),'optimizer batches or mapping')
        cost.update(command_delta=res[0]['end']['commands']-actual[0]['end']['commands'],groups=sha(pack(sequence)))
    save(folder/'budgets.json',cost)
    return res,track,chosen

@lru_cache(maxsize=1)
def arena():return rules.panel()
def confirm_dev(tape):
    from collections import Counter
    g=arena();totals=Counter()
    require(len(tape)==100 and set(r['name']for r in tape)==set(g),'E-0018 only')
    for r in tape:
        task=g[r['name']]
        totals.update(rules.rules.audit(task,r,(task.direct,task.real)))
    return dict(totals)
def assess(folder,reg,k,result,parent,track,targets):
    meta,state=result[:2]
    start=m.learn.fingerprint(state)
    receipt=j.receipt(meta);cost=digest(folder/'budgets.json')
    h=save(folder/'freeze.json',dict(registration=reg,signature=receipt,end=meta['end'],parent=j.receipt(parent[0]),
        weights=meta['weights'],budgets=cost,tag=k))
    save(folder/'freeze-proof.json',dict(digest=h))
    with j.torch.random.fork_rng(devices=[0]):
        info=seal.durable_dev(j.act.cuda_policy(state['net']),folder)
    dev=read(folder/'dev.json');physical=confirm_dev(dev)
    require(start==m.learn.fingerprint(state)and info['weights']==meta['weights'] and digest(folder/'dev.json')==info['tape']and
            physical['steps']==info['steps'] and physical.get('success',0)==info['wins'],'assessment')
    pairs={n:j.online112.compare(a,dev)for n,a in targets.items()}
    row=dict(freeze=h,receipt=dict(receipt=receipt,end=meta['end'],dev=info),physics=physical,budget=cost,track=track,
        comparison=save(folder/'pairs.json',pairs),source_wins={n:sum(int(r['success'])for r in a)for n,a in targets.items()},
        first={n:min((v['first']for v in vals['maps']if v['first']),default=None)for n,vals in pairs.items()},
        movement={n:[len(v['gained']),len(v['lost']),v['identical']]for n,v in pairs.items()})
    print(k,info['wins'],row['movement'],dict(meta['end']),flush=True)
    return save(folder/'verified.json',row)

def produce(branch):
    j.setup();sources();root=BASE/branch;ruleset=j.schedule()
    with patch.multiple(m,BASE=BASE,CODE=CODE):
        reg,check,orders=m.prep(branch)
    first=check['start']
    if first is None:
        save(root/'verified.json',dict(registration=reg,replayed=[],reason='All IDs, types, optimizer steps and group boundaries already matched.'))
        print(branch,'same groups',flush=True)
        return
    phases=m.OPTIONS[branch];todo=phases[phases.index(first):]
    prior={};chosen=None;report={};layout=j.bundle(j.LAYOUT,'A')[0]
    def point(label):
        if label in prior:return prior[label]
        return m.primary(label)if label not in phases else m.substitute(label,branch)
    for k in todo:
        d=root/k;ancestor=point(j.PREV[k])
        if chosen is None and j.NET_ORDER.index(k)>j.NET_ORDER.index('T46'):
            chosen=read(m.OLD/'T46/joint/T46-inputs.json')['units'] if branch=='joint' else j.own_units('A')
        res,track,chosen=train(d,k,reg,ancestor,point,layout,ruleset[k],chosen,orders)
        if branch=='self':
            actual=m.primary(k)
            tested={n:actual[0][n]==res[0][n]for n in ('parts','weights','end')}
            tested.update(full=m.learn.fingerprint(actual[1])==m.learn.fingerprint(res[1]),tape=actual[2]==res[2],
                    no_override=not any(p['replaced']for p in track.values()))
            print(k,tested,flush=True)
            require(all(tested.values()),'fixed order identity')
            save(root/'verified.json',dict(registration=reg,proof=m.learn.receipt(res[0]),verified=tested,identical=True,
                    track=track,budget=digest(d/'budgets.json')))
            return
        prior[k]=res
        report[k]=assess(d,reg,k,res,ancestor,track,dict(primary=m.live_dev(k),threshold=m.original_dev(branch,k)))
    save(root/'verified.json',dict(registration=reg,replayed=todo,records=report,scope='Matched GRPO exposures; full batches checked per input. Positions can differ.'))
    print(name(root),digest(root/'verified.json'),flush=True)
def dry():
    sources();m.dry()
    require(tuple(j.REPLACED)==('L38','D43','W44','W45','T46','A47','S47','W48','N49'),'order')
    require(set(units.FULL)=={'A47','S47','N49','U46'},'scope')
    reference=m.primary('R44')
    stats=confirm_dev(m.live_dev('R44'))
    require(stats['steps']==read(j.WAY/'R44/verified.json')['dev']['steps'],'physics')
    print(name(BASE),units.compare('R44',reference,reference,{},BASE),flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='dry':dry()
    else:
        require(mode in m.OPTIONS,'condition')
        produce(mode)
