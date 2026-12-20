"""M-49. Compare saved RN49/E50 frames without any new environment action or optimizer.
Original CUDA batches must reproduce the archived scores before a diagnostic transform is examined.
"""
from scope112 import *
import cutlist112
import latetotals112 as late, activation112 as act, sealedfreeze112 as seal
import numpy as np, torch, io, bisect, copy, collections
ENTRY=Path(__file__);BASE=X/'checks/fold-transfer'/digest(ENTRY)[:10]
ORD=late.seq.BASE
TAGS=('RN49','E50')
VIEWS=('grid','geometry','local')
def design():
    plan=ORD/'registration.json';m=read(plan)
    require(digest(plan)=='da9c7844de63e0d57c2a0f2790152c67daedb667dd90dda49f592ebaad733408' and
        m['spec']['cuda']==late.j.profile(torch),'different procedure or device')
    files=[ENTRY,late.ENTRY,Path(act.__file__),seal.HERE,Path(cutlist112.__file__),Path(late.ro.__file__),
           X/'scope112.py',e(94)/'policy_impl.py',plan,F/'service_axisstart49.py',X/'end112.py',
           X/'checks/service-by-source/da73f2cb50/1.json']
    return dict(inputs={name(p):digest(p) for p in files},cohorts=list(range(9)),device=m['spec']['cuda'],
        question='Separate differing batch size, approximate compression and the learned start adjustment on stored paired observations.',
        controls='Reproduce saved logits on all original batches first. Compare all shared prefixes. Repeat every differing non-first frame using both batches and a float64 head.',
        exclusions='No environment step, no policy selection, no training or change to published records. Main pair lacks saved RN49/E50 frame batches.')
def evidence(root,authority,stage):
    p=root/stage;sig=read(p/'verified.json');h=digest(p/'freeze.json');rec=read(p/'freeze.json')
    require(authority[stage]==digest(p/'verified.json') and
       sig['freeze']==h==read(p/'freeze-proof.json')['digest'] and sig['budget']==digest(p/'budgets.json'),'freeze')
    require(rec['signature']==sig['receipt']['receipt'] and rec['tag']==stage and rec['weights']==rec['signature']['weights'] and
        rec['registration']==digest(root/'registration.json'),'weight binding')
    require(read(p/'evaluation-start.json')==dict(seal=h,weights=rec['weights']) and
        read(p/'evaluation-proof.json')==dict(seal=h,score=digest(p/'score.json'),capsule=digest(p/'evaluation.bin')),'publication')
    block,links,tape,frames=seal.unpack_dev((p/'evaluation.bin').read_bytes(),h)
    score=read(p/'score.json')
    require(sig['receipt']['dev']==score and score['weights']==rec['weights'] and score['frames']==frames and
            digest(p/'public.npz')==frames['inputs'] and digest(p/'links.json')==frames['indexes'] and
            digest(p/'dev.json')==score['tape']==sha(pack(tape)),'saved observations')
    with np.load(io.BytesIO(block),allow_pickle=False)as data:
        require(set(data.files)==set(VIEWS)|{'q'},'frame schema')
        y={k:data[k]for k in data.files}
    nm=frames['distinct'];require(y['q'].shape==(nm,8)and y['local'].shape==(nm,83)and
         y['grid'].shape==(nm,64,64)and y['geometry'].shape==(nm,6)and np.isfinite(y['q']).all()and
         np.isfinite(y['local']).all()and np.all(np.diff([0]+links['cuts'])>0),'shapes')
    used=set();arg=y['q'].argmax(-1)
    raw={}
    for ride in tape:
        n=ride['name'];ii=links['tapes'][n]
        require(n.startswith('e18-dev-')and n not in raw and all(0<=idx<nm for idx in ii)and
            ''.join(str(a)for a in arg[ii])==ride['commands'],'declared selections')
        flags=y['local'][ii,623-544]
        require(flags[0]==1 and not np.any(flags[1:]),'start bit')
        raw[n]=ride;used.update(ii)
    require(len(raw)==100 and len(used)==nm,'all frames')
    folder=late.place(stage,p)
    contract=late.contract_files(folder,stage)[-1];rule=read(contract)
    meta,state,_,aux=late.j.obtain(contract.parent,rule)
    require(meta['identity']==rule and late.j.receipt(meta)==rec['signature'] and
        late.j.initial_weights(state['net'])==rec['weights'],'generation')
    return dict(raw=raw,links=links,frames=y,st=state['net'],aux=aux,contract=rule,
       report=dict(freeze=h,authority=authority[stage],contract=digest(contract),proof=digest(p/'evaluation-proof.json'),receipt=rec['signature'],score=score))
def outputs(net,x):
    seen=[]
    def capture(layer,args):seen.append(args[0])
    hook=net.head.register_forward_pre_hook(capture)
    try:out=net(*x)
    finally:hook.remove()
    require(len(seen)==1,'feature capture')
    return out,seen[0]
def asbatch(e,lo,hi):return [torch.from_numpy(e['frames'][k][lo:hi]).cuda()for k in VIEWS]
def original(e,net):
    lo=0;blocks=[];ix=[]
    for i,hi in enumerate(e['links']['cuts']):
        q,head=outputs(net,asbatch(e,lo,hi))
        require(q.cpu().numpy().tobytes()==e['frames']['q'][lo:hi].tobytes(),'original CUDA scores '+str(i))
        require(torch.equal(q,net.head(head))and head.shape==(hi-lo,627),'original head')
        blocks.append(head.clone());ix.extend([i]*(hi-lo));lo=hi
    e['features']=blocks;e['index']=ix
def reconstruction(a,b):
    cfg=b['contract'];m=b['aux'];r=cfg['inputs']['fold']['a']
    require(cfg['parent']==a['report']['receipt']['key'] and cfg['inputs']['panel']['parent']==a['report']['receipt']['weights'] and
       cfg['inputs']['units']==r['exclude'] and r==m['selection'] and not (r['first'] or r['later'])and
       m['fit']==768 and not (m['start_before']or m['later_before']),'train bound')
    fold,spare=act.perform_fold(a['st'],r['take'],r['exclude'],r['spare']if r['kind']=='direct'else None)
    model=copy.deepcopy(fold);u=m['unit'];cols=m['columns'];coef=torch.tensor(m['theta'],device='cuda',dtype=torch.float32)
    require(u==spare[1 if len(spare)>1 else 0]and cols==list(range(544,615))and
       coef.shape==(71,4)and late.j.fingerprint(coef)==m['coef'],'teacher vector')
    # Repeat only the published linear installation. No regression or coefficient selection here.
    limit=1+coef[:,1].abs().sum()
    model.head[0].weight[u,cols]=coef[:,1]
    model.head[0].weight[u,623]=limit;model.head[0].bias[u]=-limit
    model.head[2].weight[1,u]=1;model.head[2].weight[3,u]=-1
    require(all(torch.equal(t.cpu(),b['st'][k].cpu())for k,t in model.state_dict().items()),'reconstructed E50')
    return fold,dict(recipe=r,unit=u,feature_gate=float(limit),exact=True)
def compare_frame(bundle,key,index,actors,unit):
    position=bundle['index'][index];cuts=bundle['links']['cuts']
    lo=cuts[position-1]if position else 0;hi=cuts[position];j=index-lo
    require(0<=j<hi-lo,'recorded index')
    x=asbatch(bundle,lo,hi);result={};common=None
    for tag,net in actors.items():
        q,features=outputs(net,x)
        if common is None:common=features
        require(torch.equal(common,features),'unexpected trunk difference')
        score=q[j]
        if tag==key:require(score.cpu().numpy().tobytes()==bundle['frames']['q'][index].tobytes(),'original trace')
        result[tag]=grade(score)
    raw=common[j].clone()
    require(not raw[623] and float(actors['east'].head[0](common)[j,unit])<=0,'nonstart support')
    return raw.cpu(),dict(size=hi-lo,offset=lo,position=j,index=index,scores=result,features=sha(raw.cpu().numpy().tobytes()))
def grade(values):
    rank=torch.topk(values,2)
    return dict(scores=values.tolist(),choice=int(values.argmax()),margin=float(rank.values[0]-rank.values[1]))
def high_precision(actors,recipe,unit,x):
    # Promote identical, frozen features and head weights. ReLU is the only nonlinearity of this head.
    scores={};pre={};weights={}
    for k,obj in actors.items():
        v={p:h.detach().cpu().double()for p,h in obj.head.state_dict().items()};weights[k]=v
        h=v['0.weight']@x.double()+v['0.bias'];pre[k]=h
        scores[k]=v['2.weight']@h.relu()+v['2.bias']
    r=recipe;u=r['take'] if r['kind']!='direct'else r['spare']
    require(torch.equal(scores['fold'],scores['east'])and pre['east'][unit]<=0,'late teacher effect')
    q=weights['prior']['2.weight'][:,u];h=pre['prior'][u];rises={}
    if r['kind']=='direct':effect=-(q@h.relu())
    else:
        effect=q@h.clamp(max=0)
        boundary=(q@h+4).clamp(max=0)
        effect-=boundary
        rises={str(int(k)):float(v)for k,v in enumerate(boundary)if v!=0}
    diff=scores['fold']-scores['prior']
    return dict(from_head={k:grade(z)for k,z in scores.items()},pre={str(k):float(z)for k,z in zip(u,h,strict=True)},
          folded_clipping=rises,teacher_pre=float(pre['east'][unit]),analytic=effect.tolist(),
          head_delta=diff.tolist(),rounding=float((diff-effect).abs().max()))
def common(a,b,actors,rebuild):
    stats=collections.Counter();details={};column=rebuild['unit']
    require(a['raw'].keys()==b['raw'].keys(),'same panel')
    for n,r in sorted(a['raw'].items()):
        z=b['raw'][n];x=r['commands'];y=z['commands']
        first=next((k+1 for k,(u,v)in enumerate(zip(x,y))if u!=v),None)
        require(first is not None or x==y,'truncated common prefix')
        count=first or len(x);sa=a['links']['tapes'][n][:count];sb=b['links']['tapes'][n][:count]
        for field in VIEWS:
            require(np.array_equal(a['frames'][field][sa],b['frames'][field][sb]),'different shared observations '+n)
        stats['common_commands']+=count
        stats['same'if first is None else 'first'if first==1 else'later']+=1
        if first is None or first==1:continue
        xa,old=compare_frame(a,'prior',sa[-1],actors,column)
        xb,new=compare_frame(b,'east',sb[-1],actors,column)
        full=[high_precision(actors,rebuild['recipe'],column,t)for t in (xa,xb)]
        choices={k:[z['scores'][k]['choice']for z in (old,new)] for k in actors}
        double={k:[z['from_head'][k]['choice']for z in full]for k in actors}
        require(choices['prior'][0]==int(x[first-1])and choices['east'][1]==int(y[first-1]),'observed choice')
        controlled=(all(j[0]==j[1] for j in choices.values()) and choices==double)
        details[n]=dict(step=first,left=old,right=new,double=full,feature_max=float((xa-xb).abs().max()),
             stable_choice_across_batches_and_precision=controlled,fold_alone=choices['prior']!=choices['fold']and
             choices['fold']==choices['east'],outcomes=[r['success'],z['success']],steps=[len(x),len(y)])
    require(sum(stats[k]for k in ('same','first','later'))==100 and len(details)==stats['later'],'scope')
    return dict(counts=stats,later=details)
def audit_frames(e,actors,rebuild):
    tally=collections.Counter();peak=-float('inf');largest=0.
    u=rebuild['unit']
    for x in e['features']:
        q,f,v=[net.head(x)for net in actors.values()]
        first=x[:,623]==1;late_mask=~first;d=f.argmax(1)!=q.argmax(1)
        if late_mask.any():
            peak=max(peak,float(actors['east'].head[0](x)[late_mask,u].max()))
            require(peak<=0 and torch.equal(f[late_mask],v[late_mask]),'not restricted to start')
        tally.update(total=len(x),starts=int(first.sum()),later=int(late_mask.sum()),fold_first=int((first&d).sum()),
            fold_later=int((late_mask&d).sum()),east_first=int((first&(v.argmax(1)!=f.argmax(1))).sum()),
            east_later=int((late_mask&(v.argmax(1)!=f.argmax(1))).sum()))
        largest=max(largest,float((f-q).abs().max()))
    return dict(counts=tally,largest_logit_change=largest,largest_nonstart_teacher_preactivation=peak)
def audit(i,reg):
    require(i in range(9),'eligible arms')
    p=ORD/('input-'+str(i)) if i else late.work.BASE/'joint'
    summary=read(p/'verified.json')
    require(summary['registration']==digest(p/'registration.json'),'signature')
    origin=summary['rows' if i else 'records']
    a,b=[evidence(p,origin,k)for k in TAGS]
    require(a['report']['receipt']==read(p/'E50/freeze.json')['parent'],'declared RN49')
    nets=[act.cuda_policy(t['st'])for t in (a,b)]
    for e,net in zip([a,b],nets,strict=True):original(e,net)
    fold,rebuild=reconstruction(a,b)
    actors={'prior':nets[0],'fold':fold,'east':nets[1]}
    comparison=common(a,b,actors,rebuild)
    probes={k:audit_frames(z,actors,rebuild)for k,z in zip(TAGS,[a,b],strict=True)}
    refs={k:t['report']for k,t in zip(TAGS,(a,b),strict=True)}
    require(late.j.profile(torch)==read(BASE/'registration.json')['device'],'same device')
    result=dict(registration=reg,case=i,record=digest(p/'verified.json'),refs=refs,reconstruction=rebuild,
                diagnostics=probes,paired=comparison)
    h=save(BASE/(str(i)+'.json'),result)
    print(i,h,comparison['counts'],[(k,v['step'],v['fold_alone'],v['stable_choice_across_batches_and_precision'])for k,v in comparison['later'].items()],flush=True)
def summary(reg):
    doc=X/'checks/service-by-source/da73f2cb50/verified.json';meta=read(doc)
    rows={};later=[];count=collections.Counter();tapes=set();tensors=set()
    for i in range(10):
        p=doc.parent/(str(i)+'.json')
        require(digest(p)==meta['records'][str(i)],'stage comparison')
        effect=read(p)['effects']['E50']
        if i==9:
            require(effect['later']==0,'no saved inputs in primary contrast')
            continue
        r=BASE/(str(i)+'.json');z=read(r)
        require(z['registration']==reg and z['case']==i and
            {k:v for k,v in effect['affected'].items()if v>1}=={k:v['step']for k,v in z['paired']['later'].items()},'coverage')
        require(all(effect[k]==z['paired']['counts'].get(k,0)for k in ('same','first','later')),'counts')
        rows[str(i)]=digest(r)
        for k,t in z['refs'].items():
            require(read(p)['states'][k]==t['receipt'],'same actor')
            tapes.add(t['score']['tape']);tensors.add(t['receipt']['weights'])
            count.update(batches=t['score']['frames']['batches'],frames=t['score']['frames']['distinct'],steps=t['score']['steps'])
        count.update(z['paired']['counts'])
        for n,d in z['paired']['later'].items():
            later.append(dict(arm=i,map=n,first=d['step'],wins=d['outcomes'],steps=d['steps'],
                stable=d['stable_choice_across_batches_and_precision'],fold=d['fold_alone']))
    out=dict(registered=reg,stage_report=digest(doc),subjects=rows,totals=count,distinct_tapes=len(tapes),
             distinct_policies=len(tensors),details=later,primary=effect,scope='Shared prefixes only. No independence across arms. Primary first-divergence data only.')
    print(name(BASE),save(BASE/'verified.json',out),count,later,flush=True)
def main(jobs):
    late.j.setup()
    with late.ro.no_training(),torch.no_grad():
        plan=design();path=BASE/'registration.json'
        if jobs==['register']:
            print(name(BASE),save(path,plan),flush=True);return
        require(plan==read(path),'registered program');reg=digest(path)
        for arg in jobs:
            if arg=='summary':summary(reg)
            else:audit(int(arg),reg)
if __name__=='__main__':main(sys.argv[1:])
