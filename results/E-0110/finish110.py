"""Audit index. Prove archive contents, paired budgets and all final states without accessing any other split."""
from align110 import *
from compare_all110 import numbers,arm_path,diff,outcomes,labels
from collections import Counter
import datetime
def archive():
    m=mount()
    s=read(SEAL)
    filesame(MOUNT/'before.zip',s['archive'])
    with zipfile.ZipFile(MOUNT/'before.zip')as z:
        check(len(z.namelist())==s['items'],'inventory')
        for k,r in m['files'].items():check(sha(z.read(k))==r['sha']==digest(D/k),k)
        for k,r in m['code'].items():check(sha(z.read('registered/'+k))==r==digest(MOUNT/'registered'/k),k)
    root=Z/'support-v1'
    support=read(root/'seal.json')
    with zipfile.ZipFile(filesame(root/'extra.zip',support['archive']))as z:
        for k,h in support['files'].items():check(sha(z.read(k))==h==digest(D/k),k)
    out=dict(archive=s,source_files=len(m['files']),registered=len(m['code']),source_and_copy=True,extra=digest(root/'seal.json'),supplement=len(support['files']),
          old_states=len([r for r in m['roster'].values()if r['snapshot']]),dev=digest(DEV),labels=digest(labels))
    bind(Z/'recheck.json',out)
    print('archive',s['items'],out['supplement'],out['old_states'])
def totals():
    runs={}
    summaries={}
    for k in nodes:
        doc=read(Z/f'paired/threshold/{k}.json')
        bound=str(doc['consumed'])
        ext=read(Z/f'paired/aligned/{k}.json')
        check(ext['consumed']==int(bound) and ext['code']==doc['code']==digest(Z/'compare_all110.py'),k)
        for b,p in doc['points'].items():
            for section in ('records','changes'):
                check(all(ext['points'][b][section][key]==value for key,value in p[section].items()),k)
        rec=ext['points'][bound]
        summaries[k]={}
        for a,v in rec['records'].items():
            summaries[k][a]={t:v[t]for t in ('score','weights','on_path','detour','other','updates','train_commands','groups','weight_path','parent_sha')}
        if online(k):
            for a in EXTRA:check(rec['records'][a]['groups']==rec['records']['archive']['groups'],k)
        for a in (*ARMS,*EXTRA):
            label=k+'-'+reuse(k,a)
            if label in runs:continue
            base=BR/label
            closed=read(base/'closed.json')
            reg=read(filesame(base/'registration.json',closed['registration']))
            verified=read(Z/'verified'/(label+'.json'))
            check(verified['driver']==digest(Z/'verify_all110.py') and verified['end']==digest(base/'closed.json'),label)
            for b,p in closed['points'].items():
                f=output(k,a,int(b))
                filesame(f/'weights.pt',p['weights'])
                filesame(f/'dev/rides.json',p['rides'])
                check(p['key']==verified['points'][b]['key'],label)
            p=closed['points'][bound]
            meter=verified['points'][bound]
            counts=dict(runs=1,generations=verified['generations'],points=len(closed['points']),dev_rides=100*len(closed['points']),
                      dev_commands=sum(v['actions']for v in closed['points'].values()),groups=meter.get('groups',0),
                      commands=meter.get('commands',0),updates=meter['updates'],examples=meter.get('examples',0),online_runs=int(online(k)),
                      syntheses=int(k in ('W48','E50')),offline_fits=int(not online(k)and k not in ('W48','E50')))
            runs[label]=dict(**counts,registration=closed['registration'],end=verified['end'],key=closed['key'],verify=digest(Z/'verified'/(label+'.json')))
    check(len(runs)==103 and len(list((Z/'verified').glob('*.json')))==103,'Coverage')
    count={key:sum(r[key] for r in runs.values())for key in counts}
    for a in (*ARMS,*EXTRA):
        count[a]={field:sum(summaries[k][a][field]or 0 for k in nodes) for field in ('updates','train_commands','groups')}
    check(count['oldg']['updates']==count['newg']['updates']==count['hist']['updates'],'Total updates')
    extra={}
    for a in (*ARMS,*EXTRA):
        filesame(Z/'assumptions110.py',read(Z/'assumptions'/(a+'.json'))['code'])
        extra[a]={}
        for k in ('T46','E50'):
            lab='control_'+k+'-'+a
            folder=Z/'controls'/lab
            res=read(folder/'closed.json')
            filesame(folder/'registration.json',res['registration'])
            state=Z/'frozen'/lab/'0'
            filesame(state/'weights.pt',res['score']['weights'])
            filesame(state/'dev/rides.json',res['score']['rides'])
            check(numbers(state)==res['control'] and diff(outcomes(arm_path(W[k]['parent'],a)),outcomes(state))==res['effect'],lab)
            extra[a][k]=dict(phase=k,score=res['control']['score'],gained=res['effect']['gained'],lost=res['effect']['lost'],same=res['effect']['same_actions'])
    trial=read(Z/'controls/N49/closed.json')
    for i,r in enumerate(trial['trials'],1):filesame(Z/f'controls/N49/{i}/state.pt',r['state'])
    check(len(trial['trials'])==2 and trial['trials'][0]['theta']==trial['trials'][1]['theta'],'N49')
    hashes={}
    for glob in ('*.py','history.json','evidence.json','archive-v1/seal.json','support-v1/seal.json','recheck.json','paired/*/*.json','assumptions/*.json','controls/*/closed.json','panels/*/*.json','interrupted/files.json'):
        for p in Z.glob(glob):hashes[name(p)]=digest(p)
    bind(Z/'complete.json',dict(study='E-0110',counts=count,study_runs=runs,stages=summaries,controls=extra,files=hashes,
         extra_work={'N49_strict_fits':2,'N49_updates':32,'zero_step_dev_panels':10,'zero_step_dev_rides':1000,
              'excludes':'aborted attempts are documented separately. Reused R39-old and L38-old counted once.'},
         note='Historical reanchors, command-threshold pair, group-matched pair. Train prefix and label panels fixed. Not a full end-to-end reranking. Only E-0018 dev.'))
    print('main',count,'SHA',digest(Z/'complete.json'))
if __name__=='__main__':
    if sys.argv[1:]==['archive']:archive()
    else:totals()
