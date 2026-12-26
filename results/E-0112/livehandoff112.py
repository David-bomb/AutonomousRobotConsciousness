"""M-02. Score the actual R48 service examples of each run, never a borrowed selection."""
from scope112 import *
import cutlist112
import handoff112 as h,servicebank112 as b,way112 as w,freeze112 as fr
from collections import Counter
import contextlib,io
HERE=Path(__file__);BASE=X/'checks/service-prefixes'/digest(HERE)[:10]
def training(arm):
    z,sample,proof=b.service_data('R48',arm)
    rows=b.train_service();selected=sample['selected']
    states=[];commands=[];positions=[];native=[];changes=[];seen=set()
    for item in selected:
        r=rows[item['parent']];original=item['ride']
        require(item['task']==r['task_id'] and r['name']==original['name'] and original['success'] and r['required'] and
                item['task'] not in seen,'training pair')
        seen.add(item['task'])
        a,c=item['changes'];require(0<=a<c<original['steps'],'target range')
        native.append(r);positions.append(len(states))
        walk=h.course.CourseRide(r)
        for j,act in enumerate(original['commands']):
            states.append(h.observation(walk.view()));commands.append(int(act));changes.append(j in (a,c))
            require(bool(walk.step(int(act))[1])==(j+1==original['steps']),'prefix')
        require(walk.record()==original,'reference commands')
    require(z['action'].flatten().tolist()==commands and z['change'].flatten().bool().tolist()==changes and
            len(z['head'])==len(states)==len(changes),'service labels')
    return (selected,native,states,commands,positions),dict(labels=sha(pack(selected)),network=sample['weights'],
             count=len(native),steps=len(states),double=sum(changes),families=Counter(r['family']for r in native))
def inputs(arm):
    nets={};dev={};signs={}
    for k in h.TAGS:
        if arm=='hist':
            p=h.checked_index()[k]
            d=p.parent/'dev/rides.json'
            require(read(X/'handoff/registration.json')['inputs'][k]==dict(weight=digest(p),dev=digest(d)),'control')
            net=h.archival(k);dev[k]=read(d)
        else:
            m,st,*_=b.source_receipt(b.pathspec(k),arm)
            net=st['net'];dev[k]=w.measured(b.WAY/k,arm)
            rec=read(b.WAY/k/'verified.json')
            require(b.receipt(m)==rec['proof'] and m['weights']==rec['dev']['weights'] and rec['dev']['tape']==sha(pack(dev[k])),'live evidence')
        nets[k]=b.act.cpu_policy(net)
        signs[k]=dict(weights=h.initial_weights(net),rides=sha(pack(dev[k])))
    return nets,dev,signs
def run(which):
    h.torch.set_num_threads(1)
    require(which in ('hist','live'),'mode')
    hist=which=='hist'
    root=BASE/which
    source=[HERE,Path(h.__file__),X/'online112.py',Path(b.__file__),Path(w.__file__),b.SKILL_MAPS,F/'service-diagnosis-dev-20261215/required-dev.csv']
    if hist:source.extend([b.skill_ctrl()/'verified.json',X/'handoff/registration.json',X/'handoff/report.json'])
    else:
        source.extend([BASE/'hist/verified.json',b.SERVICE/'verified.json',fr.CERT/'durable.json',*[b.WAY/k/'verified.json'for k in h.TAGS]])
        require(read(fr.CERT/'durable.json')['verified']==digest(fr.CERT/'verified.json'),'finish primary first')
    reg=h.pin(root,dict(teacher='R48',score='exact two changed actions, preserved prefix, complete trajectory, autonomous CPU greedy on train. Reuse dev observations only.',scope=which),source)
    out=[]
    for arm in (('hist',)if hist else ('A','B')):
        train,data=training(arm)
        nets,dev,signs=inputs(arm)
        folder=root/arm
        with contextlib.redirect_stdout(io.StringIO()):
            result=h.analyze(nets,folder,dev,*train)
        if hist:require(result==read(X/'handoff/report.json'),'control mismatch')
        extra={};labels=h.dev_group()
        for tag in h.TAGS:
            scores=result['scores'][tag]['accuracy']
            y=read(folder/(tag+'-actions.json'))
            extra[tag]=dict(**scores,dev=sum(v['success']for v in dev[tag]),
                  detour=sum(v['success']for v in dev[tag]if labels.get(v['name'])=='detour'),
                  second_with_prefix=sum(r['second'] and r['reaches_second_prefix'] for r in y),
                  first_at_start=sum(r['first'] and r['first_start'] for r in y),
                  first_late=sum(r['first'] and not r['first_start'] for r in y))
            require(extra[tag]['second_with_prefix']==scores['second']-scores['second_off_prefix'],'second action')
        out.append(dict(inputs=signs,reported=digest(folder/'report.json'),sample=data,scores=extra))
    require(out[0]==out[-1],'A/B differences')
    save(root/'verified.json',dict(registration=reg,**out[0]))
    print(name(root),out[0]['sample'])
    for k,v in out[0]['scores'].items():print(k,*[v[j]for j in ('first','second','both','whole','second_with_prefix','success','dev','detour')])
if __name__=='__main__':run(sys.argv[1])
