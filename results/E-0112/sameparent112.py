"""H-04. Separately registered local contrasts only. Never read or replace a training bank from the main job.
Actor stays fixed per pair. Re-encode the old public inputs with the new trunk before consuming fixed labels.
"""
from end112 import *
import turnfit112 as turns
import shape112,online112
RECHECK=X/'checks/stage-data'/digest(Path(__file__))[:10]
START=('L38','D43','W44','W45')
POST=('A47','S47','W48','N49')
CCODE=END_CODE+[Path(__file__),Path(turns.__file__)]
def source_old(k):
    if k=='W45':
        x,y=hist_margin()
        return x,native_input(read(CASES)['native'])
    return read_bends('hist')
def readout(k,anchor):
    if k=='T46':
        z,stats=start_train('hist')
        return dict(actor=stats['actors'],stats=stats['policy'],returns=fingerprint(z['r']))
    if k in START:
        mat=source_old(k)
        return dict(inputs=sha(pack(mat[0])))
    t='W48' if k=='N49' else k
    return dict(canonical=digest(encroot(t,True)/'verified.json'),
                forks=digest(fork_root(t,True)/'verified.json')if k!='W48' else None)
@torch.inference_mode()
def old_panel(k,original,reference=False):
    """Keep the original order of positions and labels. Do not mix the original head features into the new policy."""
    tag_='W48' if k=='N49' else k
    z,target,facts=train_arrays(k,'hist')
    _,trips,_=canonical(tag_,'hist')
    rows=read(CASES)['native'];new=act.cpu_policy(original);width=ORDER[tag_][0]
    old_summary=act.summary_tensor(z);count=Counter();pos=0;summary=[]
    for i in range(0,len(trips),width):
        ex=[]
        for j in range(i,i+width):
            sims=course.CourseRide(rows[j]);seen=set()
            for step,c in enumerate(trips[j]['commands']):
                v=sims.view()
                if v in seen:break
                seen.add(v);ex.append(observation(v))
                require(sims.step(int(c))[1]==(step+1==trips[j]['steps']),'prefix')
        t=len(ex);s=slice(pos,pos+t)
        x,q=features(new,ex)
        require(torch.equal(z['head'][s,544:],x[:,544:]),'local observation')
        delta=q.argmax(1)!=z['action'][s]
        ac=q.argmax(1)
        if target is not None:
            measured=torch.from_numpy(target['mask'][s])
            count.update(off_mask=int((delta&~measured[torch.arange(t),ac]).sum()))
        count.update(steps=t,first=int((delta&(z['step'][s]==0)).sum()),later=int((delta&(z['step'][s]>0)).sum()),
             changed=int(delta.sum()),on_won=int((delta&z['won'][s]).sum()),on_lost=int((delta&~z['won'][s]).sum()),
             head_changed=int((x!=z['head'][s]).any(1).sum()),actor_scores=int((q!=z['q'][s]).any(1).sum()))
        summary.append(dict(offset=pos,rows=t,inputs=fingerprint(x),scores=fingerprint(q),actions=fingerprint(ac)))
        z['head'][s]=x
        pos+=t
    require(pos==len(z['head']) and count['first']+count['later']==count['changed'],'positions')
    if reference:
        require(not count['head_changed'] and not count['actor_scores'] and not count['changed'],'same teacher changed panel')
    return (z,target,dict(original=facts,policy=initial_weights(original),method='old labels, original CPU order, current trunk')),dict(stats=count,old=old_summary,
                current=act.summary_tensor(z),stages=summary)
def old_start(old,current,rows,weights,origin):
    """Retain the new R45 features and 16-unit selection. Replace only the R44 first-action returns."""
    before,legacy=old;after,meta=current
    require(legacy['actors'][0]==initial_weights(archival('R44')) and
           meta['actors'][1]==initial_weights(weights),'two original actors')
    z,tr,stats=rows
    require(stats['parent']==meta['actors'][1],'wrong panel')
    mat=dict(after,r=before['r'])
    require(mat['q'].shape==mat['r'].shape==(7680,8),'tensors')
    effect=dict(changed=int((after['r']!=before['r']).sum()),different_winner=int(((after['r']>0)!=(before['r']>0)).sum()),
                rows=int((after['r']!=before['r']).any(1).sum()),teacher=legacy['actors'][0],current=meta['actors'][0],features=meta['actors'][1])
    info=dict(meta,actors=[effect['teacher'],meta['actors'][1]],policy=sha(pack(dict(returns=legacy['policy'],encoding=meta['policy']))))
    return (mat,info,z['head'],stats),effect
def label_contrast(k):
    x=source_old(k)[0];y=training_material(k,'A')[0]
    if k=='W45':
        def events(q):return {(r['id'],r['prefix']):r for r in q['events']}
        l,r=events(x),events(y)
        common=l.keys()&r.keys()
        return dict(cases=[len(l),len(r)],shared=len(common),changed_greedy=sum(l[t]['action']!=r[t]['action']for t in common),
                    changed_returns=sum(l[t]['values']!=r[t]['values']for t in common),new=len(r)-len(common),gone=len(l)-len(common))
    role='raw'if k=='L38'else'diagonal'
    a,b=set(x['ids']),set(y['ids'])
    return dict(inputs=[len(a),len(b)],shared=len(a&b),lost=sorted(a-b),added=sorted(b-a),
        changed_records=sum(x[role][t]!=y[role][t]for t in a&b),exposure_changed=sum(x[role][t]['steps']!=y[role][t]['steps']for t in a&b),
        changed_visible=sum(x['visible'].get(t)!=y['visible'].get(t)for t in a&b)if k=='W44' else None)
def control(k):
    cpu_only();base=RECHECK/'control'/k
    reg=pin(base,dict(stage=k,purpose='unchanged labels and inputs at original policy',proof=readout(k,None)),CCODE+[CASES])
    if k=='T46':
        w=archival('R45');old=start_train('hist')
        _,effect=old_start(old,old,view_data(k,'hist'),w,None)
        require(effect['changed']==0,'same first actions')
    elif k in POST:
        t='W48'if k=='N49'else k
        (_,_,_),effect=old_panel(k,archival(PV[t]),True)
    else:raise ValueError(k)
    save(base/'verified.json',dict(registration=reg,data=effect))
    print(k,'checked',effect.get('stats',effect),flush=True)
def experiment(k):
    setup();root=RECHECK/k;rule=schedule()[k];base=WAY/k
    point=source_receipt(pathspec(k),'A');previous=source_receipt(pathspec(PREV[k]),'A')
    book=read(base/'verified.json')
    require(book['proof']==receipt(point[0]) and pair_input(pathspec(k))==book['proof'],'verified current')
    require(book['registration']==digest(base/'registration.json') and
            pair_input(pathspec(PREV[k]))==receipt(previous[0]),'same input')
    # Primary state stays in its own directory, never a continuation of this contrast.
    weights=previous[1]['net']
    key=pin(root,dict(key=k,primary=False,target=receipt(point[0]),ancestor=receipt(previous[0]),material=readout(k,previous),
             rule=rule,archive=digest(A/'seal.json'),device=profile(torch),axes='hold policy, exposure rule and seed fixed. Replace one recorded source.'),
             CCODE+[base/'verified.json',*plan_input(),*tail_inputs(),CASES])
    if k in START:
        effect=label_contrast(k)
        res,report=early_prep(root,'hist',k,key,previous,source_old(k),rule,strict_parent=False)
    elif k=='T46':
        mat,effect=old_start(start_train('hist'),start_train('A'),view_data(k,'A'),weights,previous)
        with patch.object(turns,'wait_peer',lambda *args:None):
            res,report=turns.fit_start(root,'control',key,previous,mat,rule)
        require(read(root/'control/T46-inputs.json')['units']==own_units('A'),'activation selection shifted')
    elif k in POST:
        mat,effect=old_panel(k,weights)
        with context_fit():
            res,report=shape112.carry_shape(root,'hist',k,key,previous,mat,rule,own_units('A'),side='fixed_labels',strict=False)
    else:raise ValueError(k)
    require(res[0]['end']['updates']==point[0]['end']['updates'],'equal update budget')
    net=act.cuda_policy(res[1]['net'])
    data=action_dev(net,root/'fixed')
    current=measured(WAY/k,'A');old=read(root/'fixed/dev.json')
    comparisons=dict(fixed_to_own=online112.compare(old,current))
    earlier=measured(WAY/PREV[k],'A')
    comparisons.update(parent_to_fixed=online112.compare(earlier,old),parent_to_own=online112.compare(earlier,current))
    history=save(root/'pair.json',comparisons)
    save(root/'verified.json',dict(registration=key,key=k,details=effect,paired=history,
        fixed=dict(receipt=receipt(res[0]),dev=data,measurements=report,end=res[0]['end']),
        fresh=book,comparison=tensor_diff(res[1]['net'],point[1]['net'])))
    print(k,'fixed',data['wins'],'own',book['dev']['wins'],'identical',comparisons['fixed_to_own']['identical'])
if __name__=='__main__':
    phase,mode=sys.argv[1:3]
    for k in phase.split(','):
        require(k in (*START,'T46',*POST),'phase')
        if mode=='control':control(k)
        elif mode=='contrast':experiment(k)
        else:raise ValueError(mode)
