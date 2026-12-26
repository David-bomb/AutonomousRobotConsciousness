"""E-0112. Read-only reconciliation of every consumed stream and threshold against its effective state."""
import refresh112 as stock, receipts112 as proof, ledger112 as ledger
from scope112 import *
import collections,math
BASE=X/'checks/issued-census'/digest(Path(__file__))[:10]
def validate(d,a,job):
    reg=read(d/'registration.json');identity=digest(d/'registration.json')
    require(read(d/'verified.json')['registration']==identity,'final receipt')
    people=collections.Counter();kinds=collections.Counter();counter=(True,0,0,0);prev=None;prefix=b'';cuts={}
    adjusted=d==stock.FEED/'peak'
    live={c['reference']:c['budget']for c in reg['spec']['active'][a]} if adjusted else {}
    for due,contract in ((c[0],c[-1])for c in job['contracts']):
        bound=live.get(due,due);tag=a+'-'+str(bound);sides={};byte={};rejected={}
        for arm in 'AB':
            report={};sig,m,raw,where=proof.checked(d,arm,tag,report)
            byte[arm]=m['state'];rejected[arm]=report['rejected'];sides[arm]=(sig,m['identity'],m['end'],sha(raw))
        require(sides['A']==sides['B'],'unpaired '+tag)
        t=m['identity'];config=t['config']
        require(t['branch']==tag and t['registration']==identity and t['unit']=='groups' and t['width']==contract['group'],'identity')
        require(t['budget']==bound and t['seed']==contract['seed']and t['width']==config['group'],'bound')
        require(config['method']==contract['method']and config.get('starts_per_batch',1)==contract.get('starts_per_batch',1),'fit')
        require(t['prefix']==sha(prefix) and raw.startswith(prefix)and (not prev or t['parent']==prev),'continuation')
        if not prev:first=t['parent']
        counts,sub,extra,counter=ledger.progress(counter,raw[len(prefix):],m)
        sums=read(where/'extra.json')['stats']
        require(all(sums[k]==v for k,v in counts.items())and sums['kinds']==sub,'summary vs group tape')
        if '/roads/decision' in name(d):
            for v in ('signal_groups','no_current_signal_with_batch_gradient'):
                extra['diagnostic_'+v]=extra.pop(v)
            counts['diagnostic_nonzero_advantages']=counts.pop('nonzero_advantages')
        counts.update(extra);people.update(counts);kinds.update(sub)
        cuts[str(due)]=dict(source=tag,registered=bound,actual=m['end']['commands'],count=counts,key=sig['key'],parts=sig['parts'],
            blob=byte,rejected=rejected,raw=sha(raw),start=t['before'],parent=t['parent'],tasks=t['tasks'],options=t['options'])
        prefix=raw;prev=sig['key']
    require(people['groups']==sum(kinds.values())and people['commands']==counter[2] and people['updates']==counter[3],'net amounts')
    reference=dict(original=job['cutoff'],commands=job['actual'],groups=job['groups'],updates=job['updates'],prefix=job['prefix'])
    require(due==reference['original'],'cutoff')
    return dict(folder=name(d),registration=identity,branch=a,entry=first,reference=reference,actual=people,kinds=kinds,cuts=cuts,receipt=prev)
def register():
    dirs,idx=stock.roots()
    require(len(idx)==len(dirs)==161 and set(idx)==set(dirs),'campaign')
    d={k:dict(folder=v.relative_to(X).as_posix(),budget=idx[k]['cutoff'],calls=[c[0]for c in idx[k]['contracts']])for k,v in dirs.items()}
    sam=collections.Counter(v['folder']for v in d.values())
    plan=dict(script=digest(Path(__file__)),index=digest(X/'resolved.json'),dependencies={name(Path(p.__file__)):digest(Path(p.__file__)) for p in (proof,ledger,stock)},
        rules='all synchronized blocks, both archives re-opened, group sequence cumulative; decision special advantages separately verified; local R34 offset removed only on peak',
        candidates=d,folders=sam,budgets=sum(r['budget']for r in d.values()),thresholds=sum(len(r['calls'])for r in d.values()))
    save(BASE/'scope.json',plan)
    return plan,dirs,idx
def run(args):
    proof.torch.set_num_threads(1)
    plan,directory,idx=register()
    if args==['scope']:
        print(name(BASE),plan['budgets'],plan['thresholds'],plan['folders']);return
    require(args and (set(args)<=set(plan['folders'])or args==['all']),'requested scope')
    folders=list(plan['folders'])if args==['all']else args
    reports={};batches=collections.Counter();old=collections.Counter()
    for folder in folders:
        region=X/folder
        rows=[a for a in directory if directory[a]==region]
        for n,a in enumerate(sorted(rows),1):
            obs=validate(region,a,idx[a])
            reports[a]=save(BASE/'branches'/(a+'.json'),obs)
            batches.update(obs['actual']);batches.update(cuts=len(obs['cuts']),branches=1)
            back=obs['reference'];old.update({k:back[k]for k in ('commands','groups','updates')})
            if n%10==0:print(folder,n,len(rows),flush=True)
        print(folder,'cumulative',batches['branches'],batches['cuts'],batches['commands'],flush=True)
    total=dict(scope=digest(BASE/'scope.json'),reports=reports,actual=batches,historical=old)
    if args==['all']:require(set(reports)==set(idx)and batches['cuts']==plan['thresholds'],'coverage')
    dest=BASE/('verified.json'if args==['all']else 'block-'+sha(pack(folders))[:12]+'.json')
    save(dest,total)
    print(name(dest),{k:batches[k]for k in ('branches','cuts','commands','groups','updates')})
if __name__=='__main__':run(sys.argv[1:])
