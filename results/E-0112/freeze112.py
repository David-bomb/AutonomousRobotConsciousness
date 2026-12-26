"""M1 only. One greedy evaluation per frozen policy. Record the exact public inputs, batch boundaries and network answers for offline verification."""
from end112 import *
import latebase112,end112,way112,loops112
CERT=WAY/'M1'
VER=X/'checks/frozen'/digest(Path(__file__))[:10]
CODE=END_CODE+[Path(__file__),Path(loops112.__file__),e(95)/'runtime.py',e(94)/'policy_impl.py',D/'maze/environment.py']
def signs():
    require(schedule()['M1']['cols']==[623] and schedule()['M1']['thresholds']==[1024],'mask')
    return paired_register(CERT,dict(key='M1',actor='E50',parent=pair_input(pathspec('E50')),maps=read(LAYOUT/'verified.json')['raw'],
          rule=schedule()['M1'],dev='one independent greedy ride per original E-0018 dev; verify both hashes before scoring',
          protocol='fixed chain. Report all upstream refusals and any amendments separately. No replacement and no selection.'),
          CODE+raw_inputs())
def record_steps(original,log):
    def step(l):
        mat=l.net.head[0].weight
        prev=mat.detach().clone()
        gradient=mat.grad
        mask=torch.ones(mat.shape[1],dtype=torch.bool,device='cuda');mask[623]=False
        require(not gradient[:,mask].count_nonzero(),'outside gradient')
        adam=l.optim.state.get(mat)
        m=float(adam['exp_avg'].norm()) if adam else 0
        norm=original(l)
        delta=mat.detach()-prev
        require(not delta[:,mask].count_nonzero(),'outside mask')
        now=l.optim.state[mat]
        log.append(dict(step=l.updates,norm=norm,gradient=fingerprint(gradient),nonzero=int(gradient.count_nonzero()),
                  before_m=m,m=float(now['exp_avg'].norm()),v=float(now['exp_avg_sq'].norm()),adam=fingerprint(l.optim.state_dict()),
                  moved=int(delta.count_nonzero()),delta=float(delta.norm()),maximum=float(delta.abs().max()),net=net_digest(l.net)))
        return norm
    return step
def detail(net,trips,dest):
    net.eval()
    maps=course.assess_rows('dev')
    out=[];frames=[];blocks=[];tapes=defaultdict(list);index=0
    teacher={r['name']:r for r in trips} if trips is not None else {}
    require(not teacher or len(teacher)==100,'archive')
    with torch.inference_mode():
        for i in range(0,len(maps),32):
            active=[(r['name'],course.CourseRide(r))for r in maps[i:i+32]]
            cache={}
            while active:
                views=[r.view() for _,r in active]
                new=list(dict.fromkeys(v for v in views if v not in cache))
                if new:
                    args=batch([observation(v)for v in new],'cuda')
                    q=net(*args)
                    chosen=q.argmax(1).tolist()
                    cache.update((v,(a,index+j))for j,(v,a)in enumerate(zip(new,chosen,strict=True)))
                    frames.append([t.detach().cpu().numpy()for t in (*args,q)])
                    index+=len(new);blocks.append(index)
                more=[]
                for (n,r),v in zip(active,views,strict=True):
                    action,ref=cache[v]
                    if teacher:
                        # Verification always follows the archived command sequence.
                        require(int(teacher[n]['commands'][len(tapes[n])])==action,'saved command mismatch')
                    tapes[n].append(ref)
                    if r.step(action)[1]:out.append(r.record())
                    else:more.append((n,r))
                active=more
    require(len(out)==len(tapes)==len(maps)==100,'size')
    if teacher:require({r['name']:r for r in out}==teacher,'replayed records')
    x={k:np.concatenate(part)for k,part in zip(('grid','geometry','local','q'),zip(*frames),strict=True)}
    return out,dict(inputs=save_np(dest/'public.npz',x),indexes=save(dest/'links.json',dict(tapes=tapes,cuts=blocks)),
                   distinct=index,steps=sum(map(len,tapes.values())),batches=len(blocks))
def one_dev(net,folder):
    require(digest(folder/'freeze.json')==read(folder/'freeze-proof.json')['digest'],'freeze receipt')
    require(net_digest(net)==read(folder/'freeze.json')['weights'],'frozen model')
    require(not (folder/'dev.json').exists(),'do not rerun M1')
    y,data=detail(net,None,folder)
    stats=dict(wins=sum(r['success']for r in y),steps=sum(r['steps']for r in y),bumps=sum(r['bumps']for r in y),
               weights=net_digest(net),tape=save(folder/'dev.json',y),frames=data)
    save(folder/'score.json',stats)
    return stats
def checked_eval(folder,arm,k,res,reg,series,opened,extra=None):
    require(k=='M1' and folder==CERT,'stage')
    m,st,tape,stats=res;d=folder/arm
    sig=receipt(m)
    require(all(read(folder/'sync'/a/'M1-1024.json')==sig for a in 'AB'),'joint closure')
    seal=save(d/'freeze.json',dict(signature=sig,weights=m['weights'],registration=reg,counters=m['end']))
    save(d/'freeze-proof.json',dict(digest=seal))
    wait_peer(CERT,arm,'freeze',dict(seal=seal))
    require(net_digest(act.cuda_policy(st['net']))==sig['weights'],'frozen')
    log=series.pop('monitor')
    require(len(log)==m['end']['updates'] and log[-1]['net']==sig['weights'],'steps')
    rows=[json.loads(line)for line in tape.splitlines()]
    ancestor=source_receipt(pathspec('E50'),arm)[1]['net']
    with torch.random.fork_rng(devices=[0]):
        a,b=[logits_starts(act.cuda_policy(z))for z in (ancestor,st['net'])]
    require(a['ids']==b['ids'],'same starts')
    summary=dict(advantage=sum(x!=0 for r in rows for x in r['adv']),varying=sum(r['varying'] for r in rows),
               total=sum(len(r['adv']) for r in rows),nonzero=sum(v['norm']>0 for v in log),moved=sum(v['moved']>0 for v in log),
               moment_only=sum(v['norm']==0 and v['moved']>0 for v in log),
               starts=[n for n,i,j in zip(a['ids'],a['action'],b['action'],strict=True) if i!=j],
               score_shift=float(np.abs(np.asarray(a['q'])-np.asarray(b['q'])).max()),
               margin_shift=float(np.abs(np.asarray(a['margins'])-np.asarray(b['margins'])).max()))
    note=save(d/'optimizer-audit.json',dict(trajectory=log,before=a,after=b,summary=summary))
    with patch.object(way112,'action_dev',one_dev):
        return way112.local_assess(folder,arm,k,res,reg,series,opened,dict(seal=seal,record=note,report=summary))
def worker(arm):
    ns=latebase112.NS['fit_pooled'].__globals__
    base=ns['update'];log=[]
    def monitored(*args,**kwargs):
        with patch.dict(ns,update=record_steps(base,log)):
            res,stats=prepared_online(*args,**kwargs)
        return res,dict(stats,monitor=log)
    with patch.multiple(end112,prepared_online=monitored,local_assess=checked_eval,
                  peer_inputs=lambda r,t:peer_inputs(r,[*t,'freeze'])):
        end112.run_end('M1',arm)
@torch.inference_mode()
def replay(d,data,net,results):
    require(digest(d/'links.json')==data['indexes'],'edges')
    v=read_probe(d/'public.npz',data['inputs']);edges=read(d/'links.json')
    top=[];i=0
    for j in edges['cuts']:
        require(i<j,'batch')
        q=net(*(torch.from_numpy(v[k][i:j]).cuda()for k in ('grid','geometry','local')))
        require(q.cpu().numpy().tobytes()==v['q'][i:j].tobytes(),'saved forward')
        top.extend(q.argmax(1).tolist());i=j
    require(i==len(v['q'])==data['distinct'] and len(edges['tapes'])==100,'frames')
    maps={r['name']:r for r in course.assess_rows('dev')}
    seen=set();report=[]
    for r in results:
        n=r['name'];sim=course.CourseRide(maps[n])
        for j,(key,c) in enumerate(zip(edges['tapes'][n],r['commands'],strict=True),1):
            require(0<=key<i and top[key]==int(c),'action from observation')
            a,g,l=observation(sim.view());h,w=a.shape;b=v['grid'][key]
            require(a.tobytes()==b[:h,:w].tobytes() and not b[h:,:].any() and not b[:h,w:].any(),'observed memory')
            require(np.array_equal(g,v['geometry'][key]) and v['local'][key].tobytes()==l.tobytes(),'geometry')
            require(sim.step(int(c))[1]==(r['steps']==j),'terminal')
            seen.add(key)
        require(sim.record()==r,'physics')
        report.append(loops112.trace(r,maps[n]))
    require(seen==set(range(i)) and sum(r['steps']for r in report)==data['steps'],'coverage')
    return dict(rows=report,unique=i,commands=data['steps'],wins=sum(r['success'] for r in results))
def validate():
    setup();reg=pin(VER,dict(freeze=digest(CERT/'verified.json'),archive=digest(A/'seal.json'),device=profile(torch)),CODE)
    verify=[]
    for a in 'AB':
        d=CERT/a;summary=read(CERT/'verified.json')
        res=source_receipt(pathspec('M1'),a)
        require(summary['proof']==receipt(res[0]) and summary['extra']['seal']==digest(d/'freeze.json') and
                digest(d/'optimizer-audit.json')==summary['extra']['record'],'final proof')
        out=replay(d,summary['dev']['frames'],act.cuda_policy(res[1]['net']),measured(CERT,a))
        verify.append(save(VER/(a+'.json'),out))
    require(verify[0]==verify[1],'verification')
    compare_late('M1');measure_terminal()
    save(VER/'verified.json',dict(registration=reg,replay=verify[0],terminal=digest(WAY/'terminal.json'),paired=digest(CERT/'paired.json')))
def control():
    setup();d=VER/'control'
    original=read(checked_index()['M1'].parent/'dev/rides.json')
    sealed=read(X/'local/M1-pre/closure.json')
    require(sealed['archived_weights'] and sealed['archived_commands']==100,'previous evaluation')
    reg=pin(d,dict(device=profile(torch),original=sha(pack(original)),weights=sealed['summary']['weights'],scope='read saved dev actions only'),CODE)
    net=act.cuda_policy(archival('M1'))
    require(net_digest(net)==sealed['summary']['weights'],'old parent')
    records,case=detail(net,original,d)
    checks=replay(d,case,net,records)
    require(checks['wins']==50,'old dev')
    save(d/'verified.json',dict(registration=reg,proof=case,stats=save(d/'replay.json',checks)))
    print(name(d),case,checks['wins'])
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='control':control()
    elif mode=='run':signs();run_pair(Path(__file__),CERT,[]);validate()
    elif mode=='validate':validate()
    else:worker(mode)
