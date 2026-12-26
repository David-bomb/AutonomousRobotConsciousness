"""M-19. Separate, fixed number of full pools. Never an input to a candidate."""
from scope112 import *
import transfer112 as t,stream112 as learn,courses112 as decks
import collections
HERE=Path(__file__)
ROOT=X/'checks/equal-r34'/digest(HERE)[:10]
N=384
KEY='r34-384'
LABELS=['A00','A01']
def settings():
    title=t.R34
    rows=t.src(title)
    spec={k:rows[0][k]for k in ('group','course','origin','selection_file','starts_per_batch','method','seed','learning_rate')}
    require(all(all(x[k]==v for k,v in spec.items())for x in rows),'historical differences')
    require([spec[k]for k in ('seed','group','starts_per_batch','method','selection_file')]==[95002,4,16,'grpo','uniform-diagnostic.json'],'R34')
    return dict(spec,budget=N)
def schedule(maps,cfg):
    q,f=t.standard(dict(cfg,course='retry-16-groups'),maps['base'],maps['family'],dict(t.ids_by_name(maps['retry'])))
    t.set_retry(q,cfg,[])
    base=type(q)
    class Common(base):
        def next(self):
            k,f=super().next()
            self.weak.add(k)
            return k,f
    q.__class__=Common
    return q,t.rows_of(f)
def reference(maps,cfg):
    q=decks.Independent(maps,dict.fromkeys(tid for _,tid in maps['retry']),dict(cfg,course='retry-16-groups'))
    q.begin(cfg,None)
    wanted=[]
    for i in range(N):
        tid,kind=q.take();q.weak.add(tid)
        wanted.append((tid,kind))
    r,rows=schedule(maps,cfg)
    actual=[r.next()for i in range(N)]
    require(actual==wanted and set(k for k,l in actual)<=set(rows),'independent deck')
    return dict(layout=sha(pack(actual)),distinct=len(set(k for k,l in actual)),queue=q.digest(),categories=collections.Counter(k for t,k in actual))
def prep(label):
    src=t.rx_parent(label)
    maps,proof=t.bundle(t.LAYOUT,'A')
    cfg=settings()
    reg=read(src[0]/'registration.json')['spec']
    require(reg['parent']==read(t.TX['W0']/'verified.json')['last']and src[-1]==24576,'matched W0 anchor')
    x=reference(maps,cfg)
    s=dict(label=label,study='M-19',primary=False,actor=t.pair_input(src),layout=proof['raw'],expected=x,recipe=cfg,
           unit='groups',limit=N,measure='dev E-0018 once, after 24 complete batches',updates=2*N,
           change='all seen tasks eligible for replay, identical issues, fixed complete pools, no intermediate resets, new Adam',
           accounting='receipt budget is the observed number of commands consumed, contract limit is in groups')
    t.paired_register(ROOT/label,s,[HERE,Path(t.__file__),Path(learn.__file__),Path(decks.__file__),*t.ACTIVE_CODE,*t.raw_inputs(),X/'resolved.json'])
    print(name(ROOT),label,x,flush=True)
def lane(label,arm):
    t.setup()
    folder=ROOT/label;reg,s=t.registered_spec(folder);src=t.rx_parent(label);cfg=s['recipe']
    tags=[KEY,KEY+'-dev']
    opened=t.own_input(folder,arm,[*t.raw_inputs(),*t.packed_parent(src,arm),*t.layout_files(arm),*t.peer_inputs(folder,tags)])
    m,st=t.source_receipt(src,arm)[:2]
    require(t.receipt(m)==s['actor']and m['end']['updates']==24576,'initial')
    maps,v=t.bundle(t.LAYOUT,arm);require(v['raw']==s['layout']and reference(maps,cfg)==s['expected'],'deck')
    q,rows=schedule(maps,cfg)
    model=t.new_learner(st['net'],cfg)
    require(not model.optim.state and learn.net_digest(model.net)==m['weights'],'fresh transfer')
    h={};prior=learn.fingerprint(learn.full(model,q,h))
    groups,probe=learn.sample_groups(model,q,h,cfg,rows,collect=t.fast112.Forward(model),fit=t.NS['fit_pooled'],
        halt=folder/'STOP',limit=s['limit'],verbose=True)
    require([g['applied']for g in groups]==([0]*15+[32])*24,'optimizer batches')
    require(sha(pack([(g['task'],g['kind'])for g in groups]))==s['expected']['layout'],'different treatment')
    state=learn.full(model,q,h)
    require(q.i==N and model.updates==s['updates'] and learn.fingerprint(state['queue'])==s['expected']['queue'],'end')
    require(model.commands==sum(len(v['commands'])for g in groups for v in g['rides']),'commands')
    # 'groups' tape validator checks a command threshold. Keep the independent group limit explicit.
    identity=dict(registration=reg,branch=KEY,parent=m['semantic'],unit='groups',seed=cfg['seed'],fixed_groups=N,
        budget=model.commands,observed_only=True,width=4,codec='zlib',config=cfg,before=prior,tasks=sha(pack(rows)))
    a=t.commit(folder/arm/KEY,identity,state,t.tape_text(groups),dict(probe=probe,measured=learn.stats_of(groups)))[0]
    t.wait_peer(folder,arm,KEY,t.receipt(a))
    dev=t.assess(folder,arm,KEY,model)
    require(learn.fingerprint(learn.full(model,q,h))==learn.fingerprint(state)and a['weights']==dev['weights'],'evaluation')
    save(folder/arm/'read-set.json',sorted(opened))
    save(folder/arm/'done.json',dict(registration=reg,stored=t.receipt(a),dev=dev,parent=m['semantic'],actual=a['end'],scope='M-19 only'))
def main(args):
    if args[0]=='run':
        for label in LABELS:prep(label)
        for label in LABELS:
            root=ROOT/label
            if (root/'verified.json').is_file():
                a=read(root/'verified.json')
                require(a['registration']==digest(root/'registration.json'),'previous')
                b=[t.fetch(root,k,KEY,'groups',a['actual']['commands'])[0]for k in 'AB']
                require(all(t.receipt(m)==a['stored']for m in b),'receipt')
            else:t.run_pair(HERE,root,[label])
    else:
        require(args[0]in LABELS and args[1]in ['A','B'],'role')
        lane(*args)
if __name__=='__main__':main(sys.argv[1:])
