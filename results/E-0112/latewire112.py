"""Versioned late training wrapper. Set global Python/NumPy generators explicitly like E-0110."""
import latejoin112 as join
from latejoin112 import *
import latebase112
HERE=Path(__file__)
BANK=X/'checks/late-config'/digest(HERE)[:10]
def global_policy(l,seed):
    random.seed(seed);np.random.seed(seed)
    require(fingerprint(random.getstate())==fingerprint(random.Random(seed).getstate()),'python initial')
    require(np.array_equal(np.random.get_state()[1],np.random.RandomState(seed).get_state()[1]),'numpy initial')
    return l
def create_learner(w,cfg,rate=None):
    return global_policy(stream112.new_learner(w,cfg,rate),cfg['seed'])
def prepared_online(*args,**kw):
    with patch.object(latebase112,'new_learner',create_learner):return latebase112.late_online(*args,**kw)
def verify_r45():
    setup();spec=schedule()['R45'];donor=history_parent('W45')
    layout,rec=bundle(LAYOUT,'A')
    old=X/'checks/late-online'/digest(Path(latebase112.__file__))[:10]/'R45/hist/R45-1024'
    t=read(old/'contract.json');m,st,old_tape,info=obtain(old,t)
    root=BANK/'R45'
    key=pin(root,dict(stage='R45',mode='one change to global Python and numpy seeds, torch and local shuffle already set',
            before=receipt(m),parent=donor[0],rule=spec,archive=digest(A/'seal.json'),device=profile(torch),tasks=rec['raw']),
            BASECODE+plan_input()+[HERE,Path(join.__file__),history_config('R45')])
    res,track=prepared_online(root,'hist','R45',key,donor,layout,spec)
    ref=audited('R45',res)
    co=st['rng'];rr=res[1]['rng']
    seed_diff={k:fingerprint(co[k])!=fingerprint(rr[k]) for k in co}
    same={k:v==res[0]['parts'][k] for k,v in m['parts'].items()}
    require(m['weights']==res[0]['weights'] and old_tape==res[2] and info==res[3] and
        {k for k in same if not same[k]}=={'rng'} and {k for k in seed_diff if seed_diff[k]}=={'numpy','python'},'isolated')
    for seed,src in [(95002,co),(95007,rr)]:
        require(src['python']==random.Random(seed).getstate(),'Python stream was consumed')
        n=src['numpy'];s=np.random.RandomState(seed).get_state()
        require(np.array_equal(n[1].numpy(),s[1]) and n[2:]==s[2:],'NumPy stream was consumed')
    save(root/'verified.json',dict(registration=key,track=track,history=ref,changed_rng=seed_diff,part_equal=same,full_tape_equal=True,used_global=False))
    print('matched R45',name(root),flush=True)
if __name__=='__main__':
    join.PROOF=BANK/'proof'
    for k in sys.argv[1].split(','):
        if k=='R45':verify_r45()
        else:entry(k)
