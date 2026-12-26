"""H-15. Seed global fallback generators at the same time as the existing branch-specific generators."""
import stream112 as st,drive_sources112 as launch,drive_outlets112 as transfer
from drive_sources112 import *
import latewire112 as wire
BASE_INIT=st.seed_policy
SELF=Path(__file__)
SIGN=X/'checks/alternate-seed'/digest(SELF)[:10]
def seeded(weights,seed,lr=.0001):
    return wire.global_policy(BASE_INIT(weights,seed,lr),seed)
def comparison_before_after(cfg,payload,current,probe=False):
    mode=seeded if current else BASE_INIT
    l=mode(payload,cfg['seed'],cfg.get('learning_rate',.0001))
    state=capture(l)
    def stamp(s):
        return dict(net=initial_weights(s['net']),adam=fingerprint(s['adam']),rng={k:fingerprint(v) for k,v in s['rng'].items()})
    record=dict(initial=stamp(state))
    if probe:
        layout=bundle(LAYOUT,'A')[0]
        q,rows=configure(cfg,layout,None);choose(q,cfg,None)
        tape,proof=sample_groups(l,q,{},cfg,rows,limit=1)
        record.update(first=proof,final=stamp(capture(l)),task=tape[0]['task'],tape=sha(pack(tape)),delta=net_digest(l.net)!=initial_weights(state['net']))
    return record
def proof():
    require(read(SIGN/'verified.json')['validator']==digest(SELF),'seed audit')
    return SIGN/'verified.json'
def diagnose():
    setup()
    choices=read(X/'resolved.json')['registrations']
    alt={a:blocks(row)[0] for a,row in choices.items() if blocks(row)[0]['seed']!=95002}
    require(len(alt)==17 and {c['seed'] for c in alt.values()}=={95003},'seed set')
    heads=grouping(choices)
    require(not set(heads[HEAD])&set(alt),'head needs special seed')
    labels={k:[a for a in alt if a in heads[k]] for k in (FIRST,SIB)}
    leaders=set(alt)-set(labels[FIRST])-set(labels[SIB])
    require(leaders=={a for a in alt if alt[a].get('course','').startswith('leader-native-')},'leaders')
    root=SIGN
    fields=dict(first=labels[FIRST],siblings=labels[SIB],leaders=sorted(leaders))
    key=pin(root,dict(origins=fields,configs=alt,strict=profile(torch),fixed='B12 used for diagnostic transferred starts; actual registered origins in VH-01',samples=['grpo-g16-grpo-s95003','grpo-g32-scratch-s95003']),
      [SELF,Path(wire.__file__),X/'stream112.py',X/'resolved.json',X/'early/registration.json',A/'seal.json',checked_index()['B12']])
    out={};parent=archival('B12')
    for a,c in alt.items():
        w=None if c['origin']=='scratch' else parent
        probe=a in ('grpo-g16-grpo-s95003','grpo-g32-scratch-s95003')
        before,after=[comparison_before_after(c,w,m,probe) for m in (False,True)]
        changes={}
        for times in (['initial','final'] if probe else ['initial']):
            x,y=before[times],after[times]
            diff=[k for k in x['rng'] if x['rng'][k]!=y['rng'][k]]
            require(x['net']==y['net'] and x['adam']==y['adam'] and set(diff)=={'python','numpy'},'effect '+a)
            changes[times]=diff
        if probe:
            require(all(before[t]==after[t] for t in ('first','task','tape','delta')),'learning')
            require(all(before['initial']['rng'][t]==before['final']['rng'][t] and after['initial']['rng'][t]==after['final']['rng'][t] for t in ('python','numpy')),'used')
        out[a]=dict(before=before,after=after,changes=changes)
    fingerprint_file=save(root/'changes.json',out)
    probed=[a for a in out if 'first' in out[a]['before'] and 'first' in out[a]['after']]
    spec=read(root/'registration.json')['spec']
    require(sorted(probed)==sorted(spec['samples']) and all(out[a]['after']['delta'] for a in probed),'nonconstant probes')
    verified=dict(registration=key,validator=digest(SELF),record=fingerprint_file,checked=len(out),probed=probed,origins=fields)
    save(root/'verified.json',verified)
    print(name(root),len(out),verified['probed'],{k:len(v) for k,v in fields.items()})
def run(tag,mode):
    check=proof()
    codes=[SELF,Path(wire.__file__),check]
    with patch.object(st,'seed_policy',seeded):
        if tag in ('first','siblings'):
            folder=FIRST if tag=='first' else SIB
            launch.CODE+=codes
            def wrapped(script,root,args):return run_pair(SELF,root,args)
            with patch.object(launch,'run_pair',wrapped):launch.launch(folder,mode)
        elif tag=='leaders':
            transfer.F_CODE.extend([Path(transfer.__file__),*codes])
            transfer.checked(tag)
            with patch.object(transfer.o,'transfer_input',transfer.local_rx):
                if mode=='run':transfer.prep_reg(tag);run_pair(SELF,transfer.FEED/tag,[tag])
                elif mode!='check':transfer.work_outlet(tag,mode)
        else:raise ValueError('unsupported group')
if __name__=='__main__':
    if sys.argv[1]=='control':diagnose()
    else:run(sys.argv[1],sys.argv[2])
