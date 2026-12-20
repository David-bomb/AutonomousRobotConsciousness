"""M-03 and M-01 historical anchors. Every Adam update, first actions, command ledgers."""
from online112 import *
from numerics112 import get_W48
HOME=X/'local'
def run(tag,arm,parent,cols,limit=None):
    dst=HOME/arm
    setup()
    plan=read(checked_index()[tag].parent/'config.json')
    cfg=plan['config'];seed=cfg['seed']
    ns=basic()
    tasks=read(F/'train-pools.json');tasks.update(read(F/'family-frontier/train.json'))
    rows={r['task_id']:r for pool in tasks.values() for r in pool}
    q=scheduler(ns,tasks,cfg,F/'greedy-retry')
    require(cfg['learning_rate']==.000025 and cfg['starts_per_batch']==16 and cfg['group']==4,'setup')
    l=initialize(parent,seed,cfg['learning_rate']);restrict(l.net,cols)
    trace=[]
    def record(learner):
        matrix=learner.net.head[0].weight
        before=matrix.detach().clone()
        grad=matrix.grad
        mask=torch.ones(matrix.shape[1],dtype=torch.bool,device='cuda');mask[cols]=False
        require(not torch.count_nonzero(grad[:,mask]),'gradient leaked')
        prev=learner.optim.state.get(matrix,{})
        pre=float(prev['exp_avg'].norm()) if prev else 0
        norm=objectives.update(learner)
        delta=(matrix.detach()-before)
        require(not torch.count_nonzero(delta[:,mask]),'update leaked')
        m=learner.optim.state[matrix]
        trace.append(dict(step=learner.updates,norm=norm,grad=fingerprint(grad),nonzero=int((grad!=0).sum()),
            before_m=pre,m=float(m['exp_avg'].norm()),v=float(m['exp_avg_sq'].norm()),adam=fingerprint(learner.optim.state_dict()),
            delta=float(delta.norm()),moved=int(delta.count_nonzero()),delta_max=float(delta.abs().max()),net=net_digest(learner.net)))
        return norm
    ns['update']=record
    params=dict(cfg=cfg,parent=initial_weights(parent),columns=cols,group_limit=limit,strict=profile(torch),
           archive=digest(A/'seal.json'),task_rows=sha(pack(rows)),seed=seed,
           code=seal_code([X/'online112.py',X/'local112.py',X/'engine112.py',F/'objectives.py',F/'retry_course.py']+
                 [V/f for f in ('service_window_training.py','protocol.py','night.py','pooled_groups.py')]))
    reg=save(dst/'registration.json',params)
    before=logits_starts(l.net)
    l.net.train()
    tape,h=run_groups(l,ns,q,rows,cfg,True,limit)
    st=snapshot(l,q,h)
    after=logits_starts(l.net)
    starts=dict(before=before,after=after,changed=[n for n,a,b in zip(before['ids'],before['action'],after['action']) if a!=b],
        max_score_shift=float(np.abs(np.array(before['q'])-np.array(after['q'])).max()),
        max_margin_shift=float(np.abs(np.array(before['margins'])-np.array(after['margins'])).max()))
    raw=b''.join(pack(r)+b'\n' for r in tape)
    ident=dict(registration=reg,branch=arm,parent=params['parent'],budget=cfg['budget'] if not limit else l.commands,
               width=cfg['group'],unit='groups',seed=seed)
    extra=dict(adam_steps=trace,starts=starts,nonzero_grad=sum(t['norm']>0 for t in trace),moved=sum(t['moved']>0 for t in trace),
            zero_grad_moved=sum(t['norm']==0 and t['moved']>0 for t in trace),nonzero_adv=sum(a!=0 for r in tape for a in r['advantage']),
            total_adv=sum(len(r['advantage']) for r in tape),varying=sum(r['varying'] for r in tape))
    got=load(dst,ident,False)
    if not got:
        publish(dst,ident,st,raw,extra)
        got=load(dst,ident)
    meta,state,segment,data=got
    require(all(meta['parts'][k]==fingerprint(v) for k,v in st.items()) and data==extra and segment==raw,'replay')
    dev=action_dev(l.net,dst)
    y=read(dst/'dev.json');o=read(checked_index()[tag].parent/'dev/rides.json')
    parent_rides=read(checked_index()['E50' if tag=='M1' else 'N49'].parent/'dev/rides.json')
    comparisons=dict(archived=compare(o,y),parent=compare(parent_rides,y))
    save(dst/'paired.json',comparisons)
    anchor=read(e(110)/'runs'/f'{tag}-hist/closed.json')['points']['1024']['parts']
    same={k:v==meta['parts'][k] for k,v in anchor.items()}
    matches={k:t for k,t in extra.items() if k not in ('starts','adam_steps')}
    report=dict(summary=dev,parts=same,archived_commands=comparisons['archived']['identical'],
        archived_weights=initial_weights(archival(tag))==meta['weights'],same_from_parent=comparisons['parent']['identical'],
        starts=len(starts['changed']),max_score_shift=starts['max_score_shift'],max_margin_shift=starts['max_margin_shift'],
        counters=st['counters'],key=meta['semantic'],**matches)
    save(dst/'closure.json',report)
    print(arm,report)
    return state['net']
def main():
    setup()
    archive=verify_archive()
    files=[F/'train-pools.json',F/'family-frontier/train.json',F/'greedy-retry/candidates.json',F/'greedy-retry/decisions/uniform-diagnostic.json']
    for p in files:require(digest(p)==archive[name(p)]['sha256'],name(p))
    if sys.argv[1]=='M1':
        run('M1','M1-pre',archival('E50'),[623])
    elif sys.argv[1]=='RN49':
        cols=read(F/'turntune48/registration.json')['columns']
        run('RN49','RN49-pre',archival('N49'),cols)
        net=get_W48();units=read(F/'turntune48/registration.json')['units']
        q=read(X/'numeric/strict.json');theta=q['history'][-1]['after']
        with torch.no_grad():net.head[0].weight[units,615:623]+=torch.tensor(theta,device='cuda')
        run('RN49','RN49-strict',net.state_dict(),cols)
    elif sys.argv[1]=='variant':
        run('M1','M1-expanded',archival('E50'),[623,*read(F/'turntune48/registration.json')['columns']],18)
    else:raise ValueError(sys.argv[1])
if __name__=='__main__':main()
