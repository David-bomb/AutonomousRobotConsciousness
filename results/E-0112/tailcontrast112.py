"""M-43. Paired terminal controls anchored to the frozen fresh RN49, U46 and E50.
A comparison of changed inputs, never a continuation of a model selection loop.
"""
from scope112 import *
import cutlist112
import workmatched112 as w, whole112 as gate, livehandoff112 as svc
import servicepath112 as service
import collections, contextlib, copy, io
from unittest.mock import patch
m=w.m
j=m.j
ENTRY=Path(__file__)
BASE=X/'checks/terminal-controls'/digest(ENTRY)[:10]
OLD=m.clock.HIST/'M1'
LIVE=svc.BASE/'live'
BACKUP=X/'checks/fresh-states'/digest(X/'freshcopy112.py')[:10]/'M1.json'
REG=X/'local/M1-expanded/registration.json'
CASES=('original','repeat','budget','expanded','same_all','fit_all')
REQUESTED=(623,564,592,606,578,571,613,599,557,565,593,607,579,572,614,600,558,585,586,548,550)
def check(old,new,mask):
    require(tuple(mask)==REQUESTED and len(set(mask))==21,'variant mask')
    require([len(old),len(new)]==[18,17] and all(type(t)==str and len(t)==64 and type(k)==str for t,k in old+new),'size or IDs')
    require([i+1 for i,(a,b)in enumerate(zip(old,new))if a!=b]==[10] and
        old[9][1]==new[9][1]=='retry' and old[9][0].startswith('abb21b483a')and new[9][0].startswith('d43468d4bd')
        and old[17][1]=='background','expected tenth retry and end')
    return {k:dict(order=old if k=='budget'else old[:17]if k=='repeat'else new,ends=[18 if k=='budget'else 17])for k in CASES}
def design():
    require(digest(BACKUP)=='a649fc1ef6d112cc9086843539538da459f642774bc9616734647128aa63b176','fresh backup')
    folder=OLD/'hist/M1-1024'
    h=j.obtain(folder,read(folder/'contract.json'))
    ctrl=read(OLD/'verified.json')
    require(digest(OLD/'registration.json')==ctrl['registration'] and j.receipt(h[0])==ctrl['track']['1024']['proof']
        and ctrl['points']['1024']['net_exact'] and not ctrl['points']['1024']['archival_mismatch'],'historical control')
    primary={k:m.primary(k) for k in ('RN49','U46','E50','M1')}
    for k,out in primary.items():
        cert=read(j.WAY/k/'verified.json')
        require(cert['proof']==j.receipt(out[0]) and digest(j.WAY/k/'registration.json')==cert['registration'],'live ancestry')
    n=primary['M1']
    require(n[0]['identity']['parent']==primary['E50'][0]['semantic'] and
        n[0]['semantic']=='669f54e59a95c58579c850da8efaf2b817acf6751a25a689d90dab564dfe2a3c','terminal state')
    hc=h[0]['identity'];nc=n[0]['identity']
    require(hc['tasks']==nc['tasks'] and hc['seed']==nc['seed']==95002 and
        all(a['options']['parameter_mask']==[623] for a in (hc,nc)),'same tasks')
    prior=m.lineup(h,'M1')['order'];fresh=m.lineup(n,'M1')['order']
    columns=read(REG)['columns']
    clocks=check(prior,fresh,columns)
    rule=j.schedule()['M1']
    require(rule['seed']==95002 and rule['cols']==[623] and rule['thresholds']==[1024],'base budget')
    require(digest(LIVE/'registration.json')==read(LIVE/'verified.json')['registration']and
        read(LIVE/'verified.json')['sample']['count']==134,'own train sample')
    return primary,h,clocks,rule
def tests():
    _,_,clocks,_=design()
    a,b=clocks['budget']['order'],clocks['original']['order']
    trials=[(a,b[:-1],REQUESTED),(a[:-1],b,REQUESTED),(a,a[:17],REQUESTED),
            (a,b[:5]+[b[7]]+b[6:],REQUESTED),(a,b[:9]+[(b[9][0],'background')]+b[10:],REQUESTED),
            (a,b,REQUESTED[1:]),(a,b,REQUESTED[::-1]),(a[:-1]+[(a[-1][0],'retry')],b,REQUESTED)]
    failed=[]
    for i,trial in enumerate(trials):
        try:check(*trial)
        except (ValueError,RuntimeError,AssertionError)as exc:failed.append([i,str(exc)])
        else:raise ValueError('bad mutation passed '+str(i))
    require(len(failed)==8,'refusals')
    stamp=save(BASE/'dry.json',dict(driver=digest(ENTRY),clock=sha(pack(clocks)),refusals=failed))
    print(name(BASE),stamp,flush=True)
def register():
    j.setup()
    primary,h,clocks,rule=design()
    t=read(BASE/'dry.json')
    require(t['clock']==sha(pack(clocks)) and len(t['refusals'])==8 and t['driver']==digest(ENTRY),'offline controls')
    files=[ENTRY,BASE/'dry.json',BACKUP,OLD/'verified.json',OLD/'registration.json',REG,LIVE/'verified.json',
       j.LAYOUT/'verified.json',X/'fresh-panels/E50/verified.json',X/'late/M1/durable.json',
       Path(gate.__file__),Path(svc.__file__),Path(svc.h.__file__),Path(service.__file__),Path(w.__file__),
       *[j.WAY/k/'verified.json'for k in primary],*w.CODE,*gate.END_CODE,*j.plan_input()]
    spec=dict(primary={k:j.receipt(x[0])for k,x in primary.items()},historical=j.receipt(h[0]),
        groups=clocks,seed=95002,device=j.profile(j.torch),rule=rule,columns=REQUESTED,steps=list(CASES),
        fit='only 768 native IDs, train RN49 panel and U46. Keep baseline, remove time gate, or additionally refit the same column over distinct visits.',
        control='first verify full 17-group M1 on own data, then historical 10th retry, append 18th group. Separately widen columns on own 17 groups.',
        metrics='Frozen one E-0018 dev per new point. Compare to own controls. No selection. Fixed 134 service training cases.',
        source=primary['M1'][0]['identity']['tasks'])
    print(name(BASE),j.pin(BASE,spec,files),flush=True)
def inspect_plan():
    h=digest(BASE/'registration.json');obj=read(BASE/'registration.json')
    for f,sig in obj['source'].items():require(digest(D/f)==sig,'drift '+f)
    p,former,clocks,rule=design();spec=obj['spec']
    require(pack(spec['groups'])==pack(clocks) and tuple(spec['columns'])==REQUESTED and spec['rule']==rule and
        spec['primary']=={k:j.receipt(x[0])for k,x in p.items()} and spec['historical']==j.receipt(former[0]),'input binding')
    return h,p,former,clocks,rule

def equip(r,reg,tag,k,res,parent,steps,refs,limit):
    f=r/k
    # Bind the evidence before the first and only greedy assessment of this endpoint.
    save(f/'budgets.json',dict(case=tag,groups=limit,physical=res[0]['end'],reg=reg))
    sig=w.assess(f,reg,k,res,parent,steps,refs)
    tapes=read(f/'dev.json');cases=gate.service_metrics.routes(tapes)
    pulse=w.arena()
    for rec,v in zip(tapes,cases['cases'],strict=True):
        t,_=service.inspect(rec,pulse[rec['name']])
        require(t==v,'classification check '+rec['name'])
    view=save(f/'service.json',cases)
    return tapes,dict(result=sig,service=view,classification=cases['counts'])
def shift(reg,p,tag):
    a=p['E50'];s=read(j.WAY/'E50'/'verified.json')['track']
    units=s['selection']['a'];effect=s['effect']
    require(effect['unit']==106 and effect['fit']==768 and not units['first']and not units['later'],'neutral fold')
    z,_,v=gate.view_data('E50','A')
    source=p['RN49'][1]['net'];teacher=p['U46'][1]['net']
    require(v['parent']==p['RN49'][0]['weights'] and len(z['head'])==41154,'head matrix')
    net,data=j.act.apply_east(source,teacher,z,units)
    require(data==effect and j.initial_weights(net)==a[0]['weights'],'projection identity')
    def local(k):
        require(k in ('RN49','U46'),'unexpected actor')
        return p[k][1]['net']
    params=dict(inputs={k:x[0]for k,x in p.items()})
    j.setup()
    with patch.multiple(gate,M2=BASE,archival=local):
        out,detail=gate.transfer(tag,reg,params,z,v,units,net,data)
    require(detail['slot']==106 and detail['names']==768,'transfer width')
    if tag=='start':require(out[0]['weights']==a[0]['weights'],'anchor')
    else:
        first=read(BASE/'anchor.json')['transform']
        require((detail['rows']==768 and first['fitted']==detail['fitted'])if tag=='same_all' else detail['rows']>768,'one intervention')
    return out,detail
def movement(a,b):
    return {k:v==b[0]['parts'][k] for k,v in a[0]['parts'].items()}
def replay(reg,root,p,rule,layout,clock):
    j.setup()
    reference=p['M1']
    res,track=m.aligned(root,reg,'M1',p['E50'],layout,rule,None,clock)
    require(all(movement(res,reference).values()) and res[0]['end']==reference[0]['end'] and
        res[2]==reference[2] and m.learn.fingerprint(res[1])==m.learn.fingerprint(reference[1]) and
        not any(x['replaced']for x in track.values()),'fixed order reproduction')
    return dict(control=j.receipt(res[0]),track=track,parts=movement(res,reference),tape=sha(res[2]))
def weights(a,b):
    require(set(a)==set(b),'layers')
    return {k:int((v!=b[k]).sum())for k,v in a.items()}
def train():
    j.setup();reg,p,h,clocks,rule=inspect_plan()
    layout,rec=j.bundle(j.LAYOUT,'A')
    require(rec['raw']==read(j.LAYOUT/'verified.json')['raw'],'training layout')
    before={k:m.learn.fingerprint(v[1])for k,v in p.items()}
    reports={}
    r=BASE/'original'
    _,original=shift(reg,p,'start')
    anchor=replay(reg,r,p,rule,layout,clocks['original'])
    reports['original']=save(BASE/'anchor.json',dict(registration=reg,proof=anchor,transform=original))
    print('original',anchor['parts'],original['rows'],flush=True)
    prior={k:m.live_dev(k)for k in ('RN49','U46','E50','M1')}
    historic=read(X/'local/M1-pre/dev.json')
    require(sha(pack(historic))==read(X/'local/M1-pre/closure.json')['summary']['tape']and
        h[0]['weights']==read(X/'local/M1-pre/closure.json')['summary']['weights'],'historical dev')
    for tag in CASES[1:]:
        r=BASE/tag
        report=dict(registration=reg,case=tag)
        source=p['E50'];e=prior['E50']
        active=copy.deepcopy(rule)
        if tag in ('same_all','fit_all'):
            source,detail=shift(reg,p,tag)
            e,report['E50']=equip(r,reg,tag,'E50',source,p['RN49'],detail,
                {k:prior[k]for k in ('RN49','U46','E50')},0)
            report['projection']=detail
        if tag=='expanded':active['cols']=list(REQUESTED)
        clock=clocks[tag]
        initial=m.learn.fingerprint(source[1])
        j.setup()
        out,track=m.aligned(r,reg,'M1',source,layout,active,None,clock)
        require(m.learn.fingerprint(source[1])==initial,'mutated parent')
        g=[json.loads(line)for line in out[2].splitlines()]
        expected=len(clock['order']); require(len(g)==expected and
            [x['applied']for x in g]==[0]*15+[32]+[0]*(expected-17)+[(expected-16)*2] and
            sum(x['applied'] for x in g)==2*expected,'optimizer boundaries')
        if tag=='budget':
            first=read(BASE/'repeat'/'outcomes.json')
            require(first['same_start']==source[0]['weights'] and first['rides']==sha(pack([x['rides']for x in g[:17]])),
                    'first 17 matched rides')
        refs=dict(primary=prior['M1'],E50=e,teacher=prior['U46'],historical=historic)
        if tag=='budget':refs['repeat']=read(BASE/'repeat/M1/dev.json')
        if tag=='fit_all':refs['same_all']=read(BASE/'same_all/M1/dev.json')
        record,report['M1']=equip(r,reg,tag,'M1',out,source,track,refs,expected)
        report.update(same_start=source[0]['weights'],state_comparison=dict(primary=movement(out,p['M1']),historical=movement(out,h)),
           parameters=dict(primary=weights(out[1]['net'],p['M1'][1]['net']),historical=weights(out[1]['net'],h[1]['net'])),
           columns=active['cols'],issued=sha(pack(clock)),rides=sha(pack([x['rides']for x in g])),
           varied=sum(x['varying']for x in g),nonzero=sum(v!=0 for x in g for v in x['norms']),
           nonzero_adv=sum(v!=0 for x in g for v in x['adv']),state=j.receipt(out[0]),steps=out[0]['end'])
        reports[tag]=save(r/'outcomes.json',report)
        print(tag,out[0]['end'],report['M1']['classification'],flush=True)
    require(before=={k:m.learn.fingerprint(v[1])for k,v in p.items()},'changed input')
    print(name(BASE),save(BASE/'trained.json',dict(registration=reg,reports=reports)),flush=True)

def training():
    j.cpu_only()
    reg,p,h,clocks,rule=inspect_plan()
    run=read(BASE/'trained.json')
    require(run['registration']==reg and run['reports']['original']==digest(BASE/'anchor.json'),'registration')
    data,profile=svc.training('A')
    template=read(LIVE/'verified.json')
    require(template['sample']==profile,'identical demonstration set')
    existing=LIVE/'A'
    require(digest(existing/'report.json')==template['reported'],'baseline')
    base=read(existing/'report.json')
    fixed,initial,inputs=svc.inputs('A')
    require(inputs==template['inputs'],'identity')
    known={}
    for k in svc.h.TAGS:
        f=existing/(k+'-train.json')
        require(digest(f)==base['scores'][k]['rollouts'],'prior train tape')
        known[gate.net_digest(fixed[k])]=read(f)
    original=svc.h.greedy
    def reuse(model,rows):
        key=gate.net_digest(model)
        if key not in known:known[key]=original(model,rows)
        t=known[key];require(len(t)==134 and set(t)=={v['name']for v in rows},'train map set')
        return t
    summary={}
    for tag in CASES[1:]:
        r=BASE/tag
        report=read(r/'outcomes.json')
        require(report['registration']==reg and run['reports'][tag]==digest(r/'outcomes.json'),'paired evidence')
        nets=fixed.copy();dev=initial.copy()
        pairs={}
        for k in ('E50','M1'):
            if k not in report:continue
            f=r/k
            require(report[k]['result']==digest(f/'verified.json') and report[k]['service']==digest(f/'service.json'),'evaluation proof')
            q=read(f/'verified.json')
            path=r/'hist/E50-0'if k=='E50'else r/'matched'/('M1-g'+str(len(clocks[tag]['order'])))
            cfg=read(r/'transform.json') if k=='E50' else read(path/'contract.json')
            meta,st,_,_=j.obtain(path,cfg)
            require(j.receipt(meta)==q['receipt']['receipt']and meta['identity']['registration']==reg,'generation')
            require(digest(f/'dev.json')==q['receipt']['dev']['tape'] and digest(f/'pairs.json')==q['comparison'],'assessment tapes')
            require(digest(f/'evaluation.bin')==read(f/'evaluation-proof.json')['capsule'] and
                digest(f/'freeze.json')==read(f/'freeze-proof.json')['digest']==q['freeze'],'frozen evaluation')
            nets[k]=j.act.cpu_policy(st['net']);dev[k]=read(f/'dev.json')
            require(w.confirm_dev(dev[k])==q['physics'] and gate.net_digest(nets[k])==q['receipt']['dev']['weights'],'policy and physics')
            pairs[k]={p:{x:t[x]for x in ('gained','lost','common','identical','right')}for p,t in read(f/'pairs.json').items()}
        with patch.object(svc.h,'greedy',reuse),contextlib.redirect_stdout(io.StringIO()):
            panel=svc.h.analyze(nets,r/'prefixes',dev,*data)
        require(all(panel['scores'][k]==base['scores'][k] for k in svc.h.TAGS if k not in report),'shared teacher')
        summary[tag]=dict(scores={k:v['accuracy']for k,v in panel['scores'].items()},comparisons=pairs,
            sources=report,transfer=panel['transfer'],prefixes=digest(r/'prefixes/report.json'))
        print(tag,panel['scores']['M1']['accuracy'],flush=True)
    save(BASE/'verified.json',dict(registration=reg,frozen=digest(BASE/'trained.json'),outcomes=summary))
    print(name(BASE),digest(BASE/'verified.json'))
if __name__=='__main__':
    dict(dry=tests,register=register,train=train,verify=training)[sys.argv[1]]()
