"""L-04. Recheck signed Python sources across the main pair and its registered additional controls."""
from scope112 import *
import cutlist112
import continuity112 as c
HERE=Path(__file__);U=X/'checks'
BASE=U/'code-after-m1'/digest(HERE)[:10]
OLD=U/'module-closure/054b4451a8/7757a08f2fa8f3.json'
ORD=U/'successive-inputs/e299d1b4a7'
REG='registration.json'
def run(stage):
    require(stage in ('baseline','orders','roots','complete'),'scope')
    require(digest(OLD)=='3dac2028d2eef6d9de1ff50745d75185cdad804fb8df356a16f0dde3aa708607','closure proof')
    t=read(OLD);expected=t['files'].copy()
    require(not t['changed'] and all(expected[k]==v for k,v in c.archived().items()),'primary')
    receipt={};uses={}
    def receive(f):
        require(f.is_relative_to(X) and not '..'in f.parts and permitted(f)and f.resolve()==f,'registered path')
        h=digest(f);receipt[name(f)]=h
        return read(f)
    def include(f,items):
        rows={k:h for k,h in items.items() if k.endswith('.py')}
        require(rows and all(isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h) for h in rows.values()),'no source '+name(f))
        for k,h in rows.items():
            p=D/k
            require('..'not in p.parts and name(p)==k and permitted(p)and not cutlist112.forbidden(p)
                and p.resolve()==p and expected.get(k,h)==h,'changed binding '+k)
            expected[k]=h
        uses[name(f)]=len(rows)
    def registration(f):
        obj=receive(f)
        include(f,{**obj.get('code',{}),**obj.get('sources',{}),**obj.get('source',{})})
    for k,z in t['origin'].items():
        f=X/k/REG;registration(f)
        require(receipt[name(f)]==z['file'],'primary plan '+k)
    for k in ('stage-data/2d554e00ad/'+q for q in 'L38 D43 W44 W45 T46 A47 S47 W48 N49'.split()):registration(U/k/REG)
    for k in ('controlled-groups/27c1509199/'+q for q in ('self','joint','return')):registration(U/k/REG)
    for k in ('joint-data/a898932580/joint','exclusive-extra/36d6b98fc3','terminal-controls/83cb6da5d3',
              'live-return-source/148ff03835/alternative','successive-inputs/e299d1b4a7'):registration(U/k/REG)
    for k in ('fresh-forks/continuations','fresh-panels/continuations'):registration(X/k/REG)
    lock=U/'dispersion-safety/5192d8ef34';top=receive(lock/REG);registration(lock/'plan.json')
    require(receipt[name(lock/'plan.json')]==top['plan'],'cohort')
    for k,h in top['participants'].items():
        f=D/k/REG;registration(f)
        require(receipt[name(f)]==h,'subject '+k)
    ordered=U/'dispersion-order/a4c641950d';r=receive(ordered/REG)
    z=receive(ordered/'before.json')
    require(r['before']==receipt[name(ordered/'before.json')],'seed archives')
    include(ordered/'before.json',{k:v['sha256']for k,v in z['files'].items()})
    include(ordered/REG,{name(X/'seedgroups112.py'):r['driver']})
    measure=U/'dispersion-order-dev/f393a29b0f'/REG;s=receive(measure)
    require(s['order']==receipt[name(ordered/REG)] and s['parent']==receipt[name(lock/REG)],'measurement registration')
    include(measure,{name(X/(k+'112.py')):s[v] for k,v in [('seedactions','script'),('once','driver'),('claim','lock')]})
    if stage!='baseline':
        for i in range(1,9):registration(ORD/('input-'+str(i))/REG)
    if stage in ('roots','complete'):
        for seed in ('96101','96102'):registration(U/'dispersion/fcd9cbfbda/roots'/seed/REG)
    if stage=='complete':
        for seed in ('96101','96102'):
            f=U/'seed-boundaries/d33b83d203'/seed/REG
            require(receive(f)['master']==receipt[name(U/'seed-boundaries/d33b83d203'/REG)],'secondary branch')
    delta=c.checked(expected)
    require(not delta,'changed files '+str(list(delta)[:3]))
    baseline=BASE/'baseline.json'
    if stage!='baseline':
        snap=read(baseline)
        require(all(receipt[k]==h for k,h in snap['registrations'].items()) and
              all(expected[k]==h for k,h in snap['files'].items()),'drift since baseline')
    out=dict(script=digest(HERE),primary=digest(OLD),registrations=receipt,direct=uses,files=expected,changed=delta,
        members=len(expected),added=len(expected)-len(t['files']),scope='Registered sources on disk at check time only, no claim of continuous monitoring.')
    print(name(BASE),stage,save(BASE/(stage+'.json'),out),len(receipt),len(expected),out['added'],flush=True)
if __name__=='__main__':run(sys.argv[1])
