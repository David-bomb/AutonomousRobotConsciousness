"""M-09. Paired alternative W48-owned train returns, fixed new ancestors, no result into the main chain."""
from scope112 import *
import cutlist112
import origin112 as g,freeze112 as fr,sealedfreeze112 as sf,way112 as w,stream112 as stream
import safeexec112 as guards
from unittest.mock import patch
ENTRY=Path(__file__)
ROOT=X/'checks/live-return-source'/digest(ENTRY)[:10]
CONTROL=ROOT/'format'
RUN=ROOT/'alternative'
KEY='continuations'
TAGS={'N49':'N49-16','RN49':'RN49-1024','E50':'E50-0','M1':'M1-1024'}
def shared(arm):
    original=g.train_arrays;common=g.canonical
    def use(k,_,own=False):return original(k,arm,own)
    def fix(k,_):return common(k,arm)
    with patch.multiple(g,train_arrays=use,canonical=fix):return g.prefix_data()
def paths():
    return [ENTRY,Path(g.__file__),sf.HERE,Path(cutlist112.__file__),*fr.CODE,*guards.inputs(),guards.proof(guards.TEST),guards.proof(sf.TEST)]
def validate():
    g.cpu_only()
    spec=dict(scope='after durable primary M1 only. New W48, own U46, T46, equal threshold and fixed seed. No selection. Two separate fresh arms.',
      outcomes='full 960 common prefixes, measured alternatives, gradients, first loss or command change, dev pairs per stage',
      nominal=TAGS,reference=digest(g.M09BASE/'verified.json'))
    reg=g.pin(CONTROL,spec,paths()+[g.M09BASE/'verified.json'])
    prior=shared('hist')
    require(sha(pack(prior))==read(g.M09BASE/'verified.json')['shared']==digest(g.M09BASE/'common.json'),'shared prefix source')
    require(len(prior['maps'])==960 and g.CHAIN==tuple(TAGS),'controls')
    require(all(g.schedule()[k]['thresholds']==[int(tag.split('-')[-1])] for k,tag in TAGS.items()),'threshold')
    require(all(getattr(g,key,None) for key in ('prepared_online','context_fit','fork_files','unit_files','own_units','re_files','paired_register')),'bindings')
    save(CONTROL/'verified.json',dict(registration=reg,shared=sha(pack(prior)),summary=prior['summary']))
    print(name(CONTROL),prior['summary'])
def register():
    require(read(fr.CERT/'durable.json')['verified']==digest(fr.CERT/'verified.json'),'primary complete')
    require(read(CONTROL/'verified.json')['registration']==digest(CONTROL/'registration.json'),'control')
    sources=[g.profile_base(KEY,False),g.encroot(KEY,False),g.fork_root(KEY,False)]
    base=[g.WAY/k/'verified.json'for k in TAGS]
    rules={k:g.schedule()[k]for k in TAGS}
    files=[*paths(),*g.raw_inputs(),*g.plan_input(),*g.tail_inputs(),*base,CONTROL/'verified.json',fr.CERT/'durable.json',*[r/'verified.json'for r in sources]]
    spec=dict(purpose='M-09 paired W48 continuations. Diagnostics only. No change to frozen M1.',parents={k:g.pair_input(g.pathspec(k))for k in ('T46','W48','U46')},
      stages=rules,params=g.end_settings(),maps=read(g.LAYOUT/'verified.json')['raw'],source=[read(p/'verified.json')['raw']for p in sources],
      scope='W48 owns actions and measured returns, 16 full updates, recompute RN49 and E50, its neutral compression and M1 using otherwise identical rules')
    return g.paired_register(RUN,spec,files)
def fit_m1(arm,reg,origin,layout,rule):
    ns=fr.latebase112.NS['fit_pooled'].__globals__
    with sf.hooks(),patch.dict(ns,update=fr.record_steps(ns['update'],[])):
        return g.prepared_online(RUN,arm,'M1',reg,origin,layout,rule)
def worker(arm):
    g.setup();reg,plan=g.registered_spec(RUN)
    key=KEY;d=RUN/arm
    grants=[*g.raw_inputs(),*g.layout_files(arm),*g.plan_input(),*g.tail_inputs(),*g.peer_inputs(RUN,[*TAGS.values(),'endpoints','scores']),
                *g.unit_files(arm),*g.view_files(key,arm),*g.re_files(key,arm),*g.fork_files(key,arm),
                *g.packed_parent(g.pathspec('W48'),arm),*g.packed_parent(g.pathspec('U46'),arm)]
    opened=g.own_input(RUN,arm,grants)
    parents={k:g.source_receipt(g.pathspec(k),arm)for k in plan['parents']}
    require({k:g.receipt(p[0])for k,p in parents.items()}==plan['parents'],'input receipts')
    require([g.bundle(fn(key,False),arm)[1]['raw']for fn in (g.profile_base,g.encroot,g.fork_root)]==plan['source'],'target sources')
    layout,rec=g.bundle(g.LAYOUT,arm)
    require(rec['raw']==plan['maps'],'map bank')
    units=g.own_units(arm);data=g.train_arrays('N49',arm,True)
    result={};out={}
    parent=parents['W48']
    for k,token in TAGS.items():
        rule=plan['stages'][k];g.setup()
        if k=='N49':
            with g.context_fit():res,track=g.shape112.carry_shape(RUN,arm,k,reg,parent,data,rule,units,side='W48')
            require(res[3]['summary']['mismatch']==0,'policy on own targets')
        elif k=='E50':
            panel,stats=g.act.live_panel(parent[1]['net'],layout['family']['native'],d/'RN49-panel')
            res,track=g.transition_east(RUN,arm,reg,parent,parents['U46'],panel,stats,units,plan['params'])
        elif k=='M1':res,track=fit_m1(arm,reg,parent,layout,rule)
        else:res,track=g.prepared_online(RUN,arm,k,reg,parent,layout,rule)
        m=res[0]
        require(m['identity']['branch']==token and m['identity']['parent']==parent[0]['semantic'],'phase')
        parent=res;result[k]=res
        out[k]=dict(signature=g.receipt(m),end=m['end'],trace=sha(pack(track)),tape=sha(res[2]))
        save(d/(k+'-track.json'),track)
        print(utc(),arm,k,m['end'],m['weights'],flush=True)
    save(d/'frozen.json',out);g.wait_peer(RUN,arm,'endpoints',out)
    scores={}
    for k,res in result.items():
        h=g.fingerprint(res[1]);target=d/'assessment'/k
        seal=save(target/'freeze.json',dict(signature=out[k]['signature'],weights=res[0]['weights'],registration=reg,counters=res[0]['end']))
        save(target/'freeze-proof.json',dict(digest=seal))
        with g.torch.random.fork_rng(devices=[0]):
            scores[k]=sf.durable_dev(g.act.cuda_policy(res[1]['net']),target)
        require(g.fingerprint(res[1])==h,'immutable policy')
    g.wait_peer(RUN,arm,'scores',scores)
    save(d/'reads.json',sorted(opened));save(d/'done.json',dict(registration=reg,endpoints=out,dev=scores))
def compare():
    g.setup()
    saved=read(RUN/'verified.json');require(saved['registration']==digest(RUN/'registration.json'),'signature')
    proof={};data=[];rows=[]
    for arm in 'AB':
        require(read(RUN/arm/'done.json')==saved,'peer result')
        common=shared(arm);rows.append(save(RUN/arm/'common.json',common))
        reports={}
        for k,tag in TAGS.items():
            src=g.source_receipt(g.pathspec(k),arm)
            unit,budget=('updates',16)if k=='N49'else ('transform',0)if k=='E50'else ('groups',1024)
            alt=g.fetch(RUN,arm,tag,unit,budget)
            require(g.receipt(alt[0])==saved['endpoints'][k]['signature'],'branch closure')
            if k=='M1':sf.verify_trace(alt)
            loc=RUN/arm/'assessment'/k
            y=read(loc/'dev.json');info=saved['dev'][k]
            require(info['tape']==digest(loc/'dev.json') and info['weights']==alt[0]['weights'],'alternative dev')
            replay=fr.replay(loc,info['frames'],g.act.cuda_policy(alt[1]['net']),y)
            require(replay['wins']==info['wins'],'replay')
            x=w.measured(g.WAY/k,arm);comparison=g.metrics.compare(x,y)
            report=save(RUN/arm/(k+'-pair.json'),comparison)
            reports[k]=dict(primary=sum(r['success']for r in x),own=info['wins'],first=min((r['first']for r in comparison['maps']if r['first']),default=None),
                   equal=src[0]['weights']==alt[0]['weights'],pair=report,**{u:v for u,v in comparison.items()if u!='maps'})
            if k=='N49':
                steps=[[json.loads(line) for line in z[2].splitlines()] for z in (src,alt)]
                require(all(len(s)==16 for s in steps),'budget')
                reports[k]['fit']=dict(teacher=[z[3]['summary']['teacher']for z in (src,alt)],
                  gradients=[z[3]['probe']['gradient'] for z in (src,alt)],draws=[z[0]['end']['draws']for z in (src,alt)],
                  differences={key:next((u['step']for u,v in zip(*steps,strict=True) if u[key]!=v[key]),None)for key in ('loss','norm','learned','moments')})
        data.append(reports)
    require(data[0]==data[1] and rows[0]==rows[1],'paired control')
    save(ROOT/'verified.json',dict(alternative=digest(RUN/'verified.json'),primary=digest(fr.CERT/'durable.json'),
             prefixes=rows[0],summary=common['summary'],reports=data[0]))
    print(name(ROOT),common['summary'],{k:[v['primary'],v['own']]for k,v in reports.items()})
def cli(mode):
    if mode=='control':validate();return
    with guards.install():
        if mode=='run':register();guards.PAIR(ENTRY,RUN,[]);compare()
        elif mode=='compare':compare()
        else:require(mode in ('A','B'),'arm');worker(mode)
if __name__=='__main__':cli(sys.argv[1])
