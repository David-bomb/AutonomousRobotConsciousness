"""M-38. Matched late GRPO control. At the learner boundary only task IDs and kind, cut points and pool sizes are exposed.
Replay the current order after a mismatch. Preserve each actor's own rewards, advantage and retry queue in its state.
"""
from scope112 import *
import cutlist112
import freshcopy112 as disk, joint112 as j, liveorigin112 as alt
import latebase112 as base,latewire112 as wire,stream112 as learn,lateclock112 as clock
from unittest.mock import patch
import copy
ENTRY=Path(__file__);BASE=X/'checks/late-balanced'/digest(ENTRY)[:10]
OLD=j.TRACE_DIR/'joint'
OPTIONS={'joint':j.NET_ORDER[1:],'return':list(alt.TAGS),'self':['R44']}
CODE=[ENTRY,Path(cutlist112.__file__),Path(j.__file__),Path(alt.__file__),disk.ENTRY,Path(wire.__file__),Path(clock.__file__),
      Path(learn.__file__),Path(base.__file__),*j.EVIDENCE]
def key(k):
    return k+'-'+str(j.schedule()[k]['thresholds'][-1])
def primary(k):
    p=j.pathspec(k)
    require(p[1]==key(k),'phase tag '+k)
    out=j.source_receipt(p,'A')
    require(j.receipt(out[0])==j.pair_input(p),'paired state')
    return out
def substitute(k,branch):
    if branch=='self':return primary(k)
    name_=key(k)
    if branch=='return':
        t=alt.TAGS[k];require(t==name_,'origin tag')
        sig=read(alt.RUN/'verified.json')['endpoints'][k]['signature']
        path=alt.RUN/'A'/t
    else:
        tab=read(OLD/'verified.json')['stages'][k]
        require(tab==read(OLD/k/'verified.json'),'secondary chain')
        sig=tab['proof']['receipt']
        path=OLD/k/('joint' if k=='T46'else'hist')/name_
    result=j.obtain(path,read(path/'contract.json'))
    require(j.receipt(result[0])==sig,'secondary receipt '+k)
    return result
def lineup(output,k):
    m,st,tape,_=output
    require(st['counters']==m['end']and m['identity']['branch']==key(k),'closed group state')
    g=[json.loads(line)for line in tape.splitlines()]
    spec=j.schedule()[k]
    require(len(g)==m['end']['groups']and m['end']['updates']==2*len(g),'expected optimizer cost')
    order=[];bounds=[];block=steps=pending=0
    for i,r in enumerate(g,1):
        steps+=sum(len(z['commands'])for z in r['rides'])
        require(steps==r['commands']and len(r['rides'])==4 and r['accepted']and r['group']==i,'command ledger')
        order.append((r['task'],r['kind']))
        pending+=1
        last=steps>=spec['thresholds'][block]
        flush=last or pending==16
        require(r['applied']==(2*pending if flush else 0),'flush')
        if flush:pending=0
        require(r['pending']==pending*4,'pending episodes')
        if last:bounds.append(i);block+=1
    require(block==len(spec['thresholds'])and bounds[-1]==len(order)and steps==m['end']['commands'],'all command thresholds')
    return dict(order=order,ends=bounds)
def changes(a,b):
    common=min(len(a['order']),len(b['order']))
    dl=[i+1 for i,(l,r)in enumerate(zip(a['order'],b['order']))if l!=r]
    return dict(reference=a['ends'],candidate=b['ends'],different_overlap=len(dl),common_length=common,
                first_difference=dl[0]if dl else common+1 if len(a['order'])!=len(b['order'])else None,equal=a==b)
def conditions(branch):
    clocks={};start=None;deltas={};snapshots={}
    for k in OPTIONS[branch]:
        rule=j.schedule()[k]
        if 'settings' not in rule:continue
        point=primary(k);trial=substitute(k,branch)
        a=lineup(point,k);b=lineup(trial,k)
        d=changes(a,b)
        if not d['equal']and start is None:start=k
        clocks[k]=a
        deltas[k]=dict(d,commands=[z[0]['end']['commands'] for z in (point,trial)],
            steps=[z[0]['end']['updates']for z in (point,trial)],order=[sha(pack(r)) for r in (a,b)])
        snapshots[k]=[j.receipt(z[0])for z in (point,trial)]
    return dict(start='R44'if branch=='self'else start,changes=deltas,sources=snapshots),clocks
def copy_inputs(branch):
    if branch=='self':return disk.BASE/'M1.json'
    root=BASE/branch;home=OLD if branch=='joint'else alt.RUN
    receipt=read(home/'verified.json')
    require(receipt['registration']==digest(home/'registration.json'),'trial source')
    out={};done=set()
    disk.files(home,out)
    for path,info in out.items():
        dest=root/'files'/info['sha256']
        if info['sha256']in done:continue
        if not dest.exists():save(dest,path.read_bytes())
        require(digest(dest)==info['sha256']and not os.path.samefile(path,dest),'detached copy')
        done.add(info['sha256'])
    require(all(digest(x)==r['sha256']for x,r in out.items()),'copy changed files')
    target=root/'before.json'
    save(target,dict(registration=receipt['registration'],arm=branch,files={name(k):v for k,v in out.items()},
        main=digest(disk.BASE/'M1.json'),bytes=sum(f['bytes']for f in out.values()),objects=len(done)))
    return target
def prep(branch):
    root=BASE/branch
    check,books=conditions(branch)
    if branch!='self':
        require(read(BASE/'self/verified.json')['identical'],'identity control')
    proof=copy_inputs(branch)
    require(read(disk.BASE/'M1.json')['graph']==digest(disk.CHAIN/'M1.json'),'main immutable')
    tag=save(root/'orders.json',books)
    files=[*CODE,disk.BASE/'S38.json',disk.BASE/'M1.json',proof,root/'orders.json',j.WAY/'M1/durable.json']
    if branch!='self':files.extend([BASE/'self/verified.json',OLD/'verified.json'if branch=='joint'else alt.ROOT/'verified.json'])
    reg=j.pin(root,dict(purpose='Conditional diagnostic only. At or after first mismatch lock task IDs, kinds, full group batch cuts to the fresh run. No inherited trajectories or labels at the GRPO boundary.',
        mode=branch,controller=check,head=j.schedule(),device=j.profile(j.torch),orders=tag,actors=OPTIONS[branch],
        fit='Fixed historical targets for joint. Only own W48 targets at N49 for return. No alternative labels fed into the primary actor.',
        measure='single greedy dev after fixed endpoint, no re-ranking, report all including no change'),files)
    return reg,check,books
def aligned(root,reg,k,parent,layout,rule,units,clock_):
    """Match ordinary code including optimizer flush at each boundary, changing the budget and schedule only."""
    s=parent[1]['net'];m=parent[0];prior=m['semantic']
    start=base.initial_weights(s);cfg=dict(rule['settings'],seed=rule['seed'],initial=start)
    require(m['weights']==start and cfg['starts_per_batch']==16 and cfg['group']==4,'phase config')
    q,banks=base.standard(dict(cfg,course='retry-16-groups'),layout['base'],layout['family'],dict(base.ids_by_name(layout['retry'])))
    rows=base.rows_of(banks);base.set_retry(q,cfg,[]);q.decision=cfg['selection_sha']
    learner=wire.create_learner(s,cfg);base.limit_model(learner.net,rule['cols'],units)
    require(not learner.optim.state and not learner.commands and not learner.updates,'fresh optimizer')
    order=clock_['order'];original=type(q).next
    def at(deck):
        idx=deck.i
        task,kind=original(deck)
        target,cls=order[idx]
        require(q.i==idx+1 and target in rows and task in rows,'issued map')
        if task!=target or kind!=cls:
            replaced.append([idx+1,task,kind,target,cls])
        return target,cls
    tape=b'';track={};h={};clockkey=sha(pack(clock_));collect=base.fast112.Forward(learner)
    for cut,count in zip(rule['thresholds'],clock_['ends'],strict=True):
        before=learn.fingerprint(learn.full(learner,q,h));replaced=[]
        marker=k+'-g'+str(count);folder=root/'matched'/marker
        c=dict(registration=reg,branch=marker,parent=prior,unit='groups',before=before,
            width=4,codec='zlib',config=cfg,seed=rule['seed'],clock=clockkey,limit=count,nominal=cut,observed_only=True,prefix=sha(tape),
            allowed=rule['cols'],units=units,tasks=sha(pack(rows)))
        path=folder/'contract.json';res=None
        if path.is_file():
            known=read(path);require({a:b for a,b in known.items()if a!='budget'}==c,'recovery bounds')
            res=learn.obtain(folder,known,False)
        if res is None:
            cal=learn.NS['training_temperature'](learner.net,.25)
            try:
                with patch.object(type(q),'next',at):
                    train,probe=learn.sample_groups(learner,q,h,dict(cfg,budget=cut),rows,fit=base.NS['fit_pooled'],
                        halt=root/'STOP',collect=collect,limit=count)
            finally:
                if cal:cal.remove()
            newtape=tape+learn.tape_text(train)
            res=learn.commit(folder,dict(c,budget=learner.commands),learn.full(learner,q,h),newtape,
                dict(probe=probe,policy_substitutions=replaced,stats=learn.stats_of(train)))
        else:
            h=learn.install(learner,q,res[1])
        m,st,payload,details=res
        actual=[json.loads(r)for r in payload.splitlines()]
        require(payload.startswith(tape)and len(actual)==q.i==count and [(x['task'],x['kind'])for x in actual]==order[:count],'order equality')
        require(m['end']['updates']==2*count and m['end']['commands']==sum(x['steps']for g in actual for x in g['rides']),'physical ledger')
        require(learn.fingerprint(learn.full(learner,q,h))==learn.fingerprint(st),'state equality')
        require(not actual[-1]['pending']and all(g['accepted']for g in actual),'batch boundaries')
        delta=base.check_delta(s,st['net'],rule['cols'],units)
        track[str(cut)]=dict(proof=learn.receipt(m),end=m['end'],delta=delta,replaced=details['policy_substitutions'])
        tape=payload;prior=m['semantic']
    return res,track
def original_dev(branch,k):
    folder=OLD/k if branch=='joint'else alt.RUN/'A'/'assessment'/k
    d=read(folder/'dev.json');r=read(OLD/'verified.json')['stages'][k]['proof']['dev'] if branch=='joint'else read(alt.RUN/'verified.json')['dev'][k]
    require(digest(folder/'dev.json')==r['tape'],'control dev')
    return d
def live_dev(k):
    return alt.w.measured(j.WAY/k,'A')
def produce(branch):
    j.setup()
    root=BASE/branch;rules=j.schedule()
    reg,check,books=prep(branch)
    first=check['start']
    if first is None:
        print(name(root),'already matched under the original thresholds')
        save(root/'verified.json',dict(registration=reg,replayed=[],reason='all task IDs, kinds, updates and cuts matched originally'))
        return
    phases=OPTIONS[branch];layout=j.bundle(j.LAYOUT,'A')[0];rows=layout['family']['native']
    todo=phases[phases.index(first):]
    prior={};units=None;report={}
    def point(label):
        if label in prior:return prior[label]
        if label not in phases:return primary(label)
        return substitute(label,branch)
    for k in todo:
        rule=rules[k];label=j.PREV[k];ancestor=point(label)
        w=ancestor[1]['net'];before=learn.fingerprint(ancestor[1]);d=root/k
        j.setup(rule['seed'])
        if units is None and j.NET_ORDER.index(k)>j.NET_ORDER.index('T46'):
            units=(read(OLD/'T46/joint/T46-inputs.json')['units'] if branch=='joint'else j.own_units('A'))
        if 'settings'in rule:
            res,track=aligned(d,reg,k,ancestor,layout,rule,units if k=='R46'else None,books[k])
        elif k in j.START:
            res,track=j.early_prep(d,'hist',k,reg,ancestor,j.source_old(k),rule,strict_parent=False)
        elif k=='T46':
            z,t=j.legacy_start(w,rows)
            panel,meta=j.act.live_panel(w,rows,d/'r45-native')
            with patch.object(j.turns,'wait_peer',lambda *args:None):
                res,track=j.turns.fit_start(d,'joint',reg,ancestor,(z,t,panel['head'],meta),rule)
            units=read(d/'joint/T46-inputs.json')['units']
            require(len(set(units))==16,'units')
        elif k in j.POST:
            require(branch=='joint','unexpected downstream path')
            mat,delta=j.old_panel(k,w);save(d/'contrast.json',delta)
            with j.context_fit():
                res,track=j.shape112.carry_shape(d,'hist',k,reg,ancestor,mat,rule,units,side='fixed_labels',strict=False)
        elif k=='U46':
            res,track=j.teacher(d,ancestor,reg,rows)
        elif k=='E50':
            panel,meta=j.act.live_panel(w,rows,d/'rn49-native')
            res,track=j.transition_east(d,'hist',reg,ancestor,point('U46'),panel,meta,units,j.end_settings())
        else:raise ValueError(k)
        actual=primary(k)
        require(learn.fingerprint(ancestor[1])==before,'input mutated')
        for token in ('updates','draws','groups'):
            require(actual[0]['end'].get(token)==res[0]['end'].get(token),'not equal '+token)
        if 'settings'in rule:
            a,r=[[json.loads(line)['applied']for line in v[2].splitlines()]for v in (actual,res)]
            require(a==r,'optimizer flush order')
        if branch=='self':
            same={n:actual[0][n]==res[0][n]for n in ('parts','weights','end')}
            same.update(full=learn.fingerprint(actual[1])==learn.fingerprint(res[1]),tape=actual[2]==res[2],
                    no_override=not any(p['replaced'] for p in track.values()))
            record=dict(registration=reg,proof=learn.receipt(res[0]),verified=same,identical=all(same.values()),track=track)
            print(k,same,flush=True)
            require(record['identical'],'fixed order identity')
            save(root/'verified.json',record);return
        prior[k]=res
        sealed=save(d/'frozen.json',dict(registration=reg,signature=j.receipt(res[0]),end=res[0]['end'],parent=j.receipt(ancestor[0])))
        sig=read(d/'frozen.json')
        require(sig['signature']==j.receipt(res[0]),'pre-assessment freeze')
        ref=live_dev(k);control=original_dev(branch,k)
        if (d/'verified.json').is_file():
            known=read(d/'verified.json');require(known['freeze']==sealed,'different assessment')
            info=known['receipt'];dev=read(d/'dev.json')
            require(info['dev']['tape']==digest(d/'dev.json') and info['dev']['weights']==res[0]['weights'],'resumed observation')
        else:
            info,dev=j.origin112.evaluate(root,k,res)
        pair=j.online112.compare(ref,dev);cmp=j.online112.compare(control,dev)
        table=dict(primary=pair,threshold=cmp)
        record=dict(freeze=sealed,receipt=info,primary=actual[0]['end'],track=track,
            comparison=save(d/'pairs.json',table),counts=[sum(int(r['success'])for r in seq)for seq in (ref,control,dev)],
            first={q:min((v['first']for v in vals['maps']if v['first']),default=None)for q,vals in table.items()},
            movement={q:[len(v['gained']),len(v['lost']),v['identical']]for q,v in table.items()})
        report[k]=save(d/'verified.json',record)
        print(k,record['counts'],record['movement'],dict(res[0]['end']),flush=True)
    save(root/'verified.json',dict(registration=reg,replayed=todo,records=report,scope='Matched GRPO orders at fixed cut sizes. Preparation batches retain their own teaching material. Not a new attempt to reproduce the archived champion.'))
    print(name(root),digest(root/'verified.json'))
def dry():
    tabs=conditions('self')
    require(tabs[0]['changes']['R44']['equal'],'fixed R44 record')
    for k in ('R39','R40','R43','R44'):
        p=primary(k);check=lineup(p,k)
        fake=copy.deepcopy(check);fake['order'][0]=(None,None)
        require(changes(check,fake)['first_difference']==1,'card consumption mutation')
        fake=copy.deepcopy(check);fake['ends'][-1]+=1
        require(not changes(check,fake)['equal'],'batch cut mutation')
        print(k,check['ends'],p[0]['end']['updates'])
    for n in ('commit','tape_text','obtain','sample_groups','stats_of','receipt','fingerprint','full','install'):
        require(hasattr(learn,n),'missing group API '+n)
    for n in ('source_receipt','pathspec','pair_input','own_units','turns','teacher','PREV','context_fit','legacy_start','end_settings','NET_ORDER'):
        require(hasattr(j,n),'missing chain API '+n)
    print(name(BASE),'dry check only; no training')
if __name__=='__main__':
    arm=sys.argv[1]
    if arm=='dry':dry()
    elif arm in OPTIONS:produce(arm)
    else:raise ValueError(arm)
