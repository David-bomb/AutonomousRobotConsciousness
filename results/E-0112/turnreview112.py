"""H-33: independent admission check. Rebuild every proposed turn, consumed tensor and outcome."""
from scope112 import *
import cutlist112
import turnguide112 as lab,turnarchive112 as cap,side112 as side,walkproof112 as motion
import corridor112 as corr,servicerules112 as service
import collections,numpy as np
ENTRY=Path(__file__);BASE=X/'checks/turn-confirmation'/digest(ENTRY)[:10];HOME=lab.ROOT
OPPOSE=(2,3,0,1,6,7,4,5)
def twin(relative,expected=None):
    f=HOME/'A'/relative;d=digest(f)
    require(d==digest(HOME/'B'/relative) and (expected is None or expected==d),'sides '+relative)
    return f
def displacement(grid,j):
    # Apply the reflection first, then the clockwise quarter turns.
    a=np.array([list(r)for r in grid])
    if j>=4:a=a[:,::-1]
    return [''.join(v)for v in np.rot90(a,-(j%4)).tolist()]
def permute(c,j):
    direction=c%4
    if j>=4:direction=(-direction-(c>=4))%4
    return (direction+j)%4+(4 if c>=4 else 0)
def verify_pair(row,pair,path,net):
    pos,neg=pair['original'],pair['counterfactual']
    if not pos['success']:pos,neg=neg,pos
    i=pair['step'];x,y=int(pos['commands'][i]),int(neg['commands'][i])
    require(x!=y and pos['success']and not neg['success']and (x,y)==(pair['winner'],pair['loser']),'targets')
    inputs=[];wins=[];losses=[]
    for j in range(8):
        page=dict(row,grid=displacement(row['grid'],j))
        s=side.course.CourseRide(page)
        for k in pos['commands'][:i]:require(not s.step(permute(int(k),j))[1],'premature')
        inputs.append(side.policy_impl.encode(s.view()))
        wins.append(permute(x,j));losses.append(permute(y,j))
    prior=(net(*side.batch(inputs,'cpu'))/.25).softmax(1).numpy()
    with np.load(path,allow_pickle=False)as data:
        require(set(data.files)==set(lab.NAMES),'keys')
        z={k:data[k]for k in data.files}
    for k,d in zip(lab.NAMES,lab.DTYPE,strict=True):require(z[k].dtype==np.dtype(d) and len(z[k])==8,'view shape')
    p=z['packed_grid'];grid=np.empty((len(p),p.shape[1],p.shape[2]*2),np.uint8)
    grid[:,:,::2]=p&15;grid[:,:,1::2]=p>>4
    for j,(a,b,c) in enumerate(inputs):
        n,m=a.shape
        require(np.array_equal(grid[j,:n,:m],a) and not grid[j,n:,:].any()and not grid[j,:,m:].any(),'packing and padding')
        require(np.array_equal(b,z['geometry'][j])and np.array_equal(c,z['local'][j]),'geometry and features')
    for k,raw in dict(prior=prior,winner=wins,loser=losses,weight=[pos['actual_return']]*8).items():
        require(np.array_equal(z[k],np.asarray(raw,dtype=z[k].dtype)),'column '+k)
    return z
def greedy(row,record,model,exceptions=()):
    # Recompute argmax directly, one original decision at a time. Never use a new action to change the recorded trajectory.
    sim=side.course.CourseRide(row);seen={};n=0
    for i,c in enumerate(record['commands']):
        view=sim.view()
        if i not in exceptions:
            if view not in seen:
                scores=model(*side.batch([side.policy_impl.encode(view)],'cpu'))
                seen[view]=int(scores[0].argmax().item())
            require(seen[view]==int(c),'greedy move '+row['name']+' '+str(i))
            n+=1
        require(sim.step(int(c))[1]==(i+1==record['steps']),'terminal')
    require(sim.record()==record,'observed dynamics')
    return n
def score(row,rec):
    a=motion.Arena(row);n=a.distance();m=a.least(n)
    require((n,m)==(row['shortest'],row['feasible_length']),'resource costs')
    return motion.audit(a,rec,(n,m))
def check_fork(v,alt):
    base=v['original'];a=base['commands'];b=alt['commands']
    i=next((x for x in range(min(len(a),len(b)))if a[x]!=b[x]),None)
    require(i==v['step'],'first fork')
    if i is None:
        require(alt==base and v.get('counterfactual')is None and not v['label'],'same path')
        return
    other=v['counterfactual']
    require(other['commands'][:i+1]==b[:i+1] and other['commands'][i]!=a[i],'first different command')
    changed=bool(other['success']!=base['success'])
    require(changed==v['label']==('file'in v),'did the outcome change')
    if changed:
        x,y=(other,base) if other['success']else(base,other)
        require(v['helpful']==bool(other['success']) and (v['winner'],v['loser'])==(int(x['commands'][i]),int(y['commands'][i])),'class')
def panel(rows,keys,pilot):
    helpful=[t for t,z in keys.items()if z['helpful']];families=sorted({rows[t]['family']for t in helpful})
    h=len(helpful);p=len(keys)-h;ext=len(set(helpful)-pilot)
    return dict(helpful=h,protective=p,outside=ext,families=families,gate=h>=45 and p>=8 and ext>=15 and len(families)>=6)
def validate():
    cap.verify(False)
    a=read(twin('done.json'))
    require(digest(HOME/'registration.json')==a['registration'] and all(read(HOME/'sync'/s/'complete.json')==a for s in 'AB'),'pair')
    if a['gate']:require(a==read(HOME/'verified.json')and not(HOME/'STOP').exists(),'closed')
    else:require(not(HOME/'verified.json').exists()and (HOME/'STOP').is_file(),'refusal')
    reg=read(HOME/'registration.json')
    require(all(digest(D/n)==h for n,h in reg['source'].items())and reg['spec']['before']==digest(cap.REGISTER),'inputs')
    ref=read(side.SIDESET/'A/result.json');prev=read(lab.first.SAFE_SIDE/'A/result.json')
    data=read(twin('result.json',a['result']));index=read(twin('comparison.json',a['comparison']))
    require(a['comparison']==data['comparison']and ref['cases'].keys()==prev['cases'].keys()==data['cases'].keys()==index['steps'].keys(),'universe')
    require(set(data['withheld'])==set(ref['withheld'])==set(prev['withheld']),'exclusions')
    p=cap.PANEL;w=read(p/'registered.json');details=read(p/'panel.json')
    require(w['panel']==digest(p/'panel.json') and w['listing']==digest(p/'pilot.md'),'locked pilot')
    pilot={k for k,v in details.items()if v['pilot']}
    require(len(pilot)==240,'pilot')
    rows={r['task_id']:r for r in motion.curriculum()['family']['native']}
    loc=side.own_graduate('S37');model=side.mknet(side.source_receipt(loc,'A')[1]['net'])
    require(side.pair_input(loc)==reg['spec']['teacher']['actor']==read(cap.REGISTER)['parent'],'S37')
    before=corr.OUT/'direct/verified.json';old=read(before)
    require(old['registration']==prev_registration()and old['result']==digest(lab.first.SAFE_SIDE/'A/result.json'),'prior verification')
    inputs=[ENTRY,lab.ENTRY,cap.ENTRY,cap.REGISTER,Path(cutlist112.__file__),Path(motion.__file__),X/'lengths112.py',
        Path(corr.__file__),Path(service.__file__),before,p/'registered.json',HOME/'registration.json',HOME/'A/done.json',
        HOME/'B/done.json',HOME/'verified.json'if a['gate']else HOME/'STOP']
    cfg=save(BASE/'registration.json',dict(inputs={name(q):digest(q)for q in inputs},candidate=a,rule='new diagnostic only. Direct first. No outcome subsampling. Check physical pairs and both sides.'))
    groups={q:{}for q in ('corridor','direct','rotation','combined')}
    summary=collections.Counter();origins=collections.defaultdict(collections.Counter)
    measures={};tensors=collections.defaultdict(list);cases=0;closed={}
    with side.torch.inference_mode():
        for i,k in enumerate(sorted(data['cases']),1):
            row=rows[k];d=index['steps'][k];suffix='tasks/'+k
            r=read(twin('corridor/'+suffix+'.json',ref['cases'][k]));selection=read(twin(suffix+'.json',data['cases'][k]))
            require(d['reference']==ref['cases'][k] and r['narrow_geometry']==details[k]['shape'],'corridor')
            def add(group,v):
                if 'file'in v:groups[group][k]=dict(task=k,step=v['step'],family=row['family'],helpful=v['helpful'])
            if details[k]['state']=='approved':
                require(not r.get('withheld') and r==selection and prev['cases'][k]==d['reference'] and d['chosen']=='corridor','reproduced corridor')
                for group in ('corridor','direct','rotation'):add(group,r)
                summary.update(certified=1)
            else:
                require(details[k]['state']=='withheld'and r['withheld']and not any((HOME/arm/'corridor'/(suffix+'.npz')).exists()for arm in 'AB'),'no narrow inference')
                proposals=read(twin('proposals/'+k+'.json',d['rides']))
                direct=read(twin('direct/'+suffix+'.json',d['direct']))
                rot=read(twin('rotation/'+suffix+'.json',d['rotation']))
                require(d['direct']==prev['cases'][k] and rot['original']==direct['original']and rot['proposal']==sha(pack(proposals['native'])),'first alternative')
                require(direct['method']=='native-first-only' and rot['method']=='rotation-first-only'and rot['withheld_geometry']==r['narrow_geometry'],'identity')
                for name_,v in [('direct',direct),('rotation',rot)]:
                    if 'file'in v:twin(name_+'/'+suffix+'.npz',v['file'])
                    add(name_,v)
                pr=proposals['native'];raw=proposals['rotated']
                other=dict(row,name=row['name']+'-rotation2-mirror0',parent=row['name'],grid=displacement(row['grid'],2))
                require(service.shape(other['grid'])==row['geometry'] and
                     pr['commands']==''.join(str(OPPOSE[int(c)])for c in raw['commands']),'180 degrees')
                for field in ('success','status','actual_return','steps','coverage','bumps','refuels','repairs','services','shortest','penalty'):
                    require(pr[field]==raw[field],'inversion')
                score(other,raw);score(row,pr);check_fork(rot,pr)
                n=greedy(other,raw,model)
                if rot['step'] is not None:
                    score(row,rot['counterfactual'])
                    n+=greedy(row,rot['counterfactual'],model,{rot['step']})
                if rot['label']and direct['label']:
                    verify_pair(row,rot,twin('rotation/'+suffix+'.npz',rot['file']),model)
                chosen='rotation'if rot['label']and not direct['label']else'direct'
                require(d['chosen']==chosen and selection==(rot if chosen=='rotation'else direct),'priority')
                summary.update(extra=1,argmax=n,forward=raw['steps'],projected=pr['steps'],proposed_success=raw['success'],
                    counterfactual=rot['step']is not None,retained=chosen=='rotation',
                    commands=(rot.get('counterfactual')or{}).get('steps',0),both=rot['label']and direct['label'])
                measures[k]=dict(direct=bool(direct['label']),other=bool(rot['label']),selected=chosen,score=raw['status'],
                    original=rot['original']['status'],step=rot['step'],case=d['rotation'])
            add('combined',selection)
            if 'file'in selection:
                cases+=1
                item=verify_pair(row,selection,twin(suffix+'.npz',selection['file']),model)
                for key,val in item.items():tensors[key].append(val)
                origins[d['chosen']].update(helpful=int(selection['helpful']),protective=int(not selection['helpful']),rows=8)
                closed[k]=dict(author=d['chosen'],id=selection['file'],step=selection['step'],positive=selection['helpful'],category=details[k]['category'])
            if i%80==0:print(i,cases,summary['argmax'],flush=True)
    require(summary['certified']==340 and summary['extra']==380,'scan size')
    for g,v in groups.items():require(list(v.values())==index['proposals'][g],'selection table '+g)
    counts={g:panel(rows,v,pilot)for g,v in groups.items()}
    require(counts==index['counts'] and not counts['corridor']['gate']and not counts['direct']['gate'],'confirmed first two refusals')
    choice=counts['combined']
    require(a['gate']==choice['gate'] and data['parents']==index['proposals']['combined']and
        (a['stats']['helpful'],a['stats']['protective'],a['extension'],a['families'])==
        (choice['helpful'],choice['protective'],choice['outside'],len(choice['families'])),'gate')
    with np.load(twin('native-states.npz',data['file']),allow_pickle=False)as t:
        require(set(t.files)==set(tensors),'fields')
        for k,s in tensors.items():require(np.array_equal(np.concatenate(s),t[k]),'issued '+k)
    require(a['file']==data['file'],'tensor signature')
    result=dict(registration=cfg,teacher=a,counts=counts,origins=origins,proof=save(BASE/'sources.json',closed),
         replay=summary,rows=8*cases,diagnostics=save(BASE/'turned.json',measures),status='admitted'if a['gate']else'refused')
    print(name(BASE),save(BASE/'verified.json',result),counts,origins)
def prev_registration():return digest(lab.first.SAFE_SIDE/'registration.json')
if __name__=='__main__':validate()
