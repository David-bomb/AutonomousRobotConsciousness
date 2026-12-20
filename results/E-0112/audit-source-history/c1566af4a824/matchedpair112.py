"""H-09 and H-18. Fixed pilot settings versus regenerated data. Resolve equal prefixes with different historic output."""
from matched112 import *
import stream112,collections
from unittest.mock import patch
ROOTPAIR=X/'checks/paired-long'/digest(Path(__file__))[:10]
OLDLONG=X/'checks/matched/long'/ (digest(X/'matched112.py')[:10]+'-own')
def diff_pair(u,v):
    body=dict(groups=[len(u),len(v)],first={},last=[dict(commands=x[-1]['commands'],updates=x[-1]['updates']) for x in (u,v)])
    for i,(a,b) in enumerate(zip(u,v)):
        for k in ('mean_loss','max_grad','clip_fraction','task','kind','wins','varying','rides','commands','updates'):
            if k not in body['first'] and a[k]!=b[k]:
                body['first'][k]=dict(group=i+1,left=a[k] if k!='rides' else sha(pack(a[k])),right=b[k] if k!='rides' else sha(pack(b[k])))
        if a['rides']!=b['rides'] and 'action' not in body['first']:
            for j,(r,s) in enumerate(zip(a['rides'],b['rides'])):
                if r['commands']!=s['commands']:
                    x,y=r['commands'],s['commands']
                    d=next((k for k,(g,h) in enumerate(zip(x,y)) if g!=h),min(len(x),len(y)))
                    body['first']['action']=dict(group=i+1,member=j+1,step=d+1,same_task=a['task']==b['task'],left=x[d:d+1],right=y[d:d+1],prefix=sha(x[:d].encode()))
                    break
    return body
def register_pair():
    setup();r=read(X/'resolved.json')['registrations']
    cases={key:screening(key) for key in ('long','service','detour')}
    require(sum(len(h)for h in cases.values())==12,'12 schedules')
    select=[n for n in r if n.endswith(('long-achieved-adaptive','long-achieved-near')) and 'scratch' not in n]
    require(len(select)==2 and select[0].endswith('adaptive'),'labels')
    cfg=schedules('long');program={k:cfg[k] for k in select};p=[program[k] for k in select]
    clean=lambda seq:[{k:v for k,v in c.items() if k!='course'} for c in seq]
    require(clean(p[0])==clean(p[1]) and all(c['far_per_six']==0 for c in p[0]),'same long proportions')
    verify=read(OLDLONG/'verified.json');report=read(OLDLONG/'report.json')
    require(verify['registration']==digest(OLDLONG/'registration.json') and verify['report']==digest(OLDLONG/'report.json') and report['bank']==digest(OLDLONG/'bank.z'),'long inputs')
    actor=digest(checked_index()['R34']);require(p[0][0]['source_weights']==actor and report['target']==p[0][0]['long_achieved_bank'],'R34 and bank')
    require(digest(CASES)==p[0][0]['family_bank'],'family')
    sources=[*C_MATCH,Path(__file__),X/'resolved.json',CASES,F/'train-pools.json',OLDLONG/'verified.json',OLDLONG/'report.json',OLDLONG/'bank.z',
              *[F/'runs'/a/'groups.jsonl'for a in select]]
    spec=dict(schedules=cases,program=program,order=select,parent=actor,device=profile(torch),archive=digest(A/'seal.json'),
           rule='Fixed historical settings only. Strict CUDA control from archived R34. 16384 and 65536 through first observed action difference. Full paired accounting only on fresh A/B. No pilot scores.')
    reg=pin(ROOTPAIR,spec,sources)
    u,v=[list(historical_tape(a,262144)) for a in select]
    diff=diff_pair(u,v)
    require(diff['first']['mean_loss']['group']==16 and diff['first']['action']['same_task'],'case')
    hashes={}
    for b in [16384,65536,131072,262144]:
        weights=[F/'runs'/a/str(b)/'weights.pt'for a in select]
        before,after=[torch.load(f,map_location='cpu',weights_only=True)['state']for f in weights]
        hashes[str(b)]=dict(source=[digest(f) for f in weights],content=[initial_weights(x) for x in [before,after]],
               elements=sum(int((before[n]!=after[n]).sum()) for n in before),max_abs=max(float((before[n]-after[n]).abs().max())for n in before))
    save(ROOTPAIR/'historical.json',dict(registration=reg,difference=diff,weights=hashes,order=select))
    print(name(ROOTPAIR),'archive',diff['first']['action'],flush=True)
def episode(index):
    setup();reg,plan=registered_spec(ROOTPAIR)
    a=plan['order'][index];jobs=plan['program'][a][:2];cfg=jobs[0]
    add=json.loads(zlib.decompress((OLDLONG/'bank.z').read_bytes()))
    q,ps=make_queue('long',add,dict(base=read(F/'train-pools.json'),family=read(CASES)),cfg,True)
    rows=rows_of(ps);w=archival('R34')
    require(digest(checked_index()['R34'])==plan['parent'],'source')
    l=new_learner(w,cfg);fn=fast112.Forward(l)
    parent='ref-'+plan['parent'];tape=b'';h={};arm='adaptive' if index==0 else 'near'
    steps=[]
    with patch.object(stream112,'wait_peer',lambda *args:None):
        for c in jobs:
            q.begin_block(c)
            active={k:v for k,v in c.items() if k not in ('source_weights','family_bank',TOKENS['long'])}
            parent,tape,h=block(ROOTPAIR,arm,a,active,reg,parent,l,q,h,rows,tape,fit=NS['fit_pooled'],collect=fn,
                             options=dict(bank=digest(OLDLONG/'bank.z'),mixture=c['far_per_six'],identity=net_digest(l.net)))
            d=ROOTPAIR/arm/tag(a,c['budget']);m,s,log,detail=obtain(d,read(d/'contract.json'))
            require(m['end']['updates']==2*m['end']['groups'] and tape==log,'ledger')
            steps.append(dict(end=m['end'],parts=m['parts'],tape=sha(log),extra=m['extra'],weights=m['weights']))
    z=read(ROOTPAIR/'historical.json')
    data=[json.loads(line)for line in tape.splitlines()]
    diff=diff_pair(list(historical_tape(a,65536)),data)
    save(ROOTPAIR/(arm+'.json'),dict(registration=reg,runs=steps,historical=diff))
    print(arm,'strict',steps[-1]['end'],diff['first'].get('action'),flush=True)
def finish():
    root=ROOTPAIR
    results=[read(root/(k+'.json')) for k in ('adaptive','near')]
    require(results[0]['registration']==results[1]['registration']==digest(root/'registration.json'),'plan')
    require(results[0]['runs']==results[1]['runs'],'strict difference')
    save(root/'verified.json',dict(registration=results[0]['registration'],proof=results[0]['runs'],archive=digest(root/'historical.json'),identical=True))
    print('strict matches',name(root))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='run':register_pair();episode(0);episode(1);finish()
    elif mode=='plan':register_pair()
    else:episode(int(mode))
