"""H-08. Optional fixed-local-threshold diagnostic from the same complete R34, not a parent.
Run only after the actual cumulative cutoffs and their proof. No additional evaluation maps.
"""
from scope112 import *
import safeexec112 as guards,onward112 as dispatch,peakproof112 as validator
from unittest.mock import patch
import copy
o=dispatch.transfer.o
HERE=Path(__file__)
PRIMARY=X/'supply/peak'
HOME=X/'local-offset';ROOT=HOME/'supply/peak'
OUT=X/'checks/rate-offset'/digest(HERE)[:10]
OLD=[65522,196594,458738]
def translate(p):
    require(p['kind']=='peak' and p['abs_commands']!=o.SHIFT==65550 and len(p['active'])==2,'control unnecessary')
    cfg=copy.deepcopy(p)
    cfg.update(primary=False,rule='restore same R34, fixed local cutoffs. No descendants, no dev.',
        protocol='diagnostic H-08, preserve old local thresholds even if cumulative budget changes')
    sizes=[]
    for a,items in cfg['active'].items():
        sizes.append(len(items))
        require([c['reference']for c in items]==OLD[:len(items)],'historic schedule')
        for c in items:
            require(c['total']==c['reference']+o.SHIFT==c['budget']+p['abs_commands'],'primary time')
            c['budget']=c['reference'];c['total']=p['abs_commands']+c['reference']
    require(sorted(sizes)==[2,3],'control shape')
    return cfg
def initial():
    r=X/'online/A11';s=read(r/'registration.json')['spec']
    require(read(r/'verified.json')['registration']==digest(r/'registration.json'),'A11 proof')
    k=read(r/'verified.json')['outcomes'][s['name']+'-65536']
    require(k['commands']==73405 and k['updates']==984 and k['groups']==492,'physical')
    return k
def dry():
    v=initial()
    mock=dict(kind='peak',abs_commands=v['commands'],active={str(n):[dict(reference=c,total=c+65550,budget=c+65550-v['commands'])for c in OLD[:n]]for n in (2,3)})
    out=translate(mock)
    neg=copy.deepcopy(mock);neg['active']['2'][0]['total']+=1
    for bad in (neg,dict(mock,abs_commands=o.SHIFT)):
        try:translate(bad)
        except ValueError:pass
        else:raise ValueError('unnecessary shift accepted')
    proof=dict(code=digest(HERE),parent=v['semantic'],original=mock,control=out,negative=2)
    save(OUT/'contract.json',proof);print(name(OUT),out['active']['3'],flush=True)
def register():
    dispatch.confirm();dispatch.transfer.checked('peak')
    proof=validator.ROOT/'supply/peak/verified.json'
    require(proof.exists()and read(proof)['check']==digest(Path(validator.legacy.__file__)),'cumulative control before local diagnostic')
    pr=read(PRIMARY/'registration.json');out=read(PRIMARY/'verified.json')
    require(out['registration']==digest(PRIMARY/'registration.json')and
        all(digest(D/k)==v for k,v in pr['source'].items()),'primary pin')
    p=pr['spec'];require(p['start']['key']==initial()['semantic']==read(OUT/'contract.json')['parent'],'starting point')
    spec=translate(p)
    inherited={k:spec.pop(k) for k in ('archive','device')}
    spec['cumulative_control']=digest(PRIMARY/'verified.json')
    facts=[Path(guards.__file__),guards.proof(guards.TEST),*guards.inputs(),OUT/'contract.json',
        HERE,Path(validator.__file__),Path(validator.legacy.__file__),proof,PRIMARY/'registration.json']
    guards.PUBLISH(ROOT,spec,[*facts,*[D/q for q in pr['source']]])
    require(read(ROOT/'registration.json')['spec']==dict(spec,**inherited),'device or archive changed')
def reset(l,q,st,c):
    dispatch.install_safe(l,q,st)
    absolute=l.commands;origin=q.i
    require(absolute==73405 and origin==492 and l.updates==984 and c['budget']==c['reference']==OLD[0]
            and absolute+c['budget']==c['total'] and l.optim.state,'full R34 restore')
    o.align_scheduler(q,origin)
    l.commands=0;l.updates=0;l.last_loss=0.
    for block in l.optim.param_groups:block['lr']=c['learning_rate']
    return origin
def report():
    legacy=validator.legacy
    with patch.object(legacy,'X',HOME),patch.object(legacy,'BASE',OUT),patch.object(legacy,'parent',validator.parent):
        legacy.run(['supply/peak'])
    records={};summary={}
    for root in (PRIMARY,ROOT):
        cfg=read(root/'registration.json')['spec']
        for k,states in cfg['active'].items():
            for ix,state in enumerate(states):
                signature,r,t=legacy.replay.paired_read(root,k+'-'+str(state['budget']))
                rows=t.splitlines();grp=json.loads(rows[-1])
                require(json.loads(rows[-2])['commands']<state['budget']<=grp['commands'],'cut')
                item=dict(actual=grp['commands'],total=grp['commands']+cfg['abs_commands'],groups=len(rows),
                    updates=grp['updates'],parts=signature['parts'],key=signature['key'],target=state['budget'])
                key=k+'#'+str(state['reference'])
                if root==PRIMARY:records[key]=item,rows
                else:
                    orig,baseline=records[key]
                    n=min(len(rows),len(baseline))
                    require(n>=16,'shorter than 16')
                    def signature_(row):
                        g=json.loads(row);return g['task'],g['kind'],g['rides']
                    diff=next((i+1 for i,(u,v)in enumerate(zip(rows,baseline))if u!=v),None)
                    changed=next((i+1 for i,(u,v)in enumerate(zip(rows,baseline))if u!=v and signature_(u)!=signature_(v)),None)
                    require(changed is None or changed>16,'lost first 16')
                    summary[key]=dict(cumulative=orig,local=item,comparable=n,first_record=diff,first_draw_or_ride=changed)
    require(len(summary)==5 and read(ROOT/'verified.json')['registration']==digest(ROOT/'registration.json'),'full')
    save(OUT/'verified.json',dict(primary=digest(PRIMARY/'verified.json'),local=digest(ROOT/'verified.json'),
        validation=digest(OUT/'supply/peak/verified.json'),script=digest(HERE),cuts=summary))
    print(name(OUT),{q:(v['cumulative']['actual'],v['local']['actual'],v['first_draw_or_ride'])for q,v in summary.items()})
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':dry()
    elif mode=='report':report()
    elif mode=='run':
        register();guards.PAIR(HERE,ROOT,[])
    else:
        require(mode in ('A','B') and read(ROOT/'registration.json')['spec']['primary'] is False,'arm')
        dispatch.confirm();dispatch.transfer.checked('peak')
        with guards.install(),patch.object(o,'FEED',ROOT.parent),patch.object(o,'transfer_input',dispatch.transfer.local_rx),patch.object(o,'reset_peak',reset):
            o.work_outlet('peak',mode)
