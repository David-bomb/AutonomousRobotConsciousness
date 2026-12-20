"""H-03/H-12. Join every accepted S38 decision to the actual winning journey.
Distinguish old source names, old task identities and old commands. No learner or held data.
"""
from scope112 import *
import stock112 as stock,side112 as side,studentproof112 as stu
import numpy as np
from collections import Counter
HERE=Path(__file__);BASE=X/'checks/side-attribution'/digest(HERE)[:10]
def old():
    folder=stock.E9_ROOT/'native/hist'
    proof=read(stock.stock_proof())
    info=read(folder/'result.json')
    require(info['pool']==proof['original_771']==digest(folder/'pool.json'),'wrong legacy bank')
    task=read(folder/'pool.json')['best']
    require(sha(pack(task))==proof['physical'],'contents')
    labels={}
    for t,tag in info['links'].items():
        require(task[t]['source']=='online','missing branch')
        branch=task[t]['locator'][0]
        require(labels.setdefault(branch,tag)==tag,'aliases')
    require(len(labels)==len(set(labels.values()))==16 and set(labels)<=set(read(X/'resolved.json')['registrations']),'reference roles')
    require(all((v['source']=='online' and v['locator'][0]in labels)==(t in info['links'])for t,v in task.items()),'stale group')
    p=X/'checks/students/S38'/(digest(X/'apprentice112.py')[:10]+'.json')
    require(digest(p)==proof['student'],'historical reconstruction')
    return task,labels,read(p)['parents']
def sidefiles(home,arms):
    cert=read(home/'verified.json')
    require(cert['registration']==digest(home/'registration.json') and cert['gate'],'refused bank')
    paths=[home/a for a in arms]
    for p in paths:require(digest(p/'result.json')==cert['result'],'manifest')
    root=paths[0];meta=read(root/'result.json')
    for p in paths:require(digest(p/'native-states.npz')==meta['file'],'tensor file')
    parents={};cases={}
    for row in meta['parents']:
        t=row['task']
        require(t not in parents,'multiple decisions')
        part='tasks/'+t
        for p in paths:require(digest(p/(part+'.json'))==meta['cases'][t],'task checksum')
        c=read(root/(part+'.json'))
        for p in paths:require(digest(p/(part+'.npz'))==c['file'],'decision bytes')
        i=row['step'];x,y=c['original'],c['counterfactual']
        require(i==c['step'] and c['helpful']==row['helpful']==bool(y['success']) and x['success']!=y['success'],'fork class')
        u,v=(y,x)if c['helpful']else(x,y)
        require(u['commands'][:i]==v['commands'][:i] and int(u['commands'][i])==c['winner']!=c['loser']==int(v['commands'][i]),'decision')
        parents[t]=row;cases[t]=c
    return parents,cases
def source(v):
    if v['source']=='online':return v['locator'][0]
    return v['source']
def paired(oldset,newset):
    a=set(oldset);b=set(newset)
    return dict(common=len(a&b),lost=sorted(a-b),added=sorted(b-a))
def run(live):
    archive,lut,earlier=old();oldhome=side.shelf()
    previous,prev_cases=sidefiles(oldhome,['hist'])
    require(len(previous)==82 and earlier.keys()==previous.keys() and sum(earlier.values())==49152,'archived subset')
    if live:
        control=BASE/'archive/verified.json';require(read(control)['code']==digest(HERE),'historical proof')
        home=stu.st.LEARN/'S38';receipt=stu.qu.verified(home);spec=read(home/'registration.json')['spec']
        logs=stu.OUT/'S38-addresses.json';counts=read(logs)['side'];issued=read(stu.OUT/'S38.json')
        require(issued['registration']==receipt['registration'] and issued['evidence']==digest(logs),'confirmed stream')
        require(receipt['outcomes']['S38-2048']['exposures']==counts,'actual')
        choices=[p for p in (X/'side',X/'native-direct')if(p/'verified.json').is_file()and read(p/'verified.json')['result']==spec['side']]
        require(len(choices)==1,'side origin')
        support=choices[0];parents,cases=sidefiles(support,'AB')
        pools=[stock.bundle(stock.INVENTORY,a) for a in 'AB']
        require(pools[0]==pools[1],'signed bank')
        pool=pools[0][0]['best']
        first=read(X/'side/registration.json')['spec']
        require(first['teacher']['pool']==pools[0][1]['raw'],'not the same inventory')
        split=read(X/'side/A/result.json')['withheld']
    else:
        pool=archive;counts=earlier;support=oldhome;parents=previous;cases=prev_cases;split=[]
    require(set(counts)<=set(parents)<=set(pool)and sum(counts.values())==49152,'addresses')
    output={};maps=Counter();calls=Counter();by_branch=Counter();rows=Counter()
    for t,p in parents.items():
        v=pool[t];r=v['record'];br=source(v);c=cases[t];tag=lut.get(br)
        require(r['success'] and r['steps']==len(r['commands']),'bank labels')
        prior=archive.get(t);sc=prev_cases.get(t)
        labels=['all',('positive'if p['helpful']else'protective'),'route:'+v['source']]
        if tag:labels.append('same16')
        if t in earlier:labels.append('same82')
        if t in earlier and source(archive[t])in lut:labels.append('same24')
        if prior and prior['record']['commands']==r['commands']:labels.append('unchanged-route')
        if sc and (sc['step'],sc['winner'],sc['loser'],sc['helpful'])==(c['step'],c['winner'],c['loser'],c['helpful']):labels.append('same-choice')
        if t in split:
            require(c.get('method')=='native-first-only','unapproved geometry')
            labels.append('direct')
        n=counts.get(t,0)
        maps.update(labels);calls.update({key:n for key in labels})
        by_branch[br]+=n;rows[br]+=1
        output[t]=dict(hits=n,labels=labels,prior=earlier.get(t,0),source=br,locator=v.get('locator'),reference=tag,
            journey=sha(pack(r)),commands=sha(r['commands'].encode()),decision=c['file'],step=c['step'],winner=c['winner'],loser=c['loser'])
    require(calls['positive']==32768 and calls['protective']==16384,'strata')
    if not live:
        require(maps['same16']==24 and calls['same16']==16717 and len(set(by_branch)&set(lut))==16,'reference mismatch')
    dest=BASE/('live'if live else'archive')
    save(dest/'verified.json',dict(code=digest(HERE),historical=not live,models=lut,inventory=sha(pack(pool)),bank=digest(support/'verified.json'),
        signed_student=digest(stu.OUT/'S38.json')if live else read(stock.stock_proof())['student'],
        by_task=save(dest/'issued.json',output),comparison=paired(earlier,parents),maps=maps,calls=calls,branches=rows,hits=by_branch,
        definitions='same16 uses branch names, same24 and same82 use task identifiers. Label counts are not measurements of individual gradients.'))
    print(name(dest),dict(maps),dict(calls))
if __name__=='__main__':
    require(sys.argv[1]in ('archive','live'),'mode')
    run(sys.argv[1]=='live')
