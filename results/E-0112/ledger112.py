"""Read-only, two-sided verifier for issued training groups. Nothing is selected using a score."""
from proofsources112 import *
import math,re,sys
OUT=X/'checks/ledger'/digest(Path(__file__))[:10]
def progress(old,tape,r):
    cfg=r['identity']['config'];w=cfg['group'];n=cfg.get('starts_per_batch',1)
    first,previous,steps,updates=old
    bound=r['identity']['budget']
    require(steps<bound,'redundant threshold')
    unit=collections.Counter();kinds=collections.Counter()
    pending=0;counts=collections.Counter()
    for i,raw in enumerate(tape.splitlines(),1):
        g=json.loads(raw);v=g['rides']
        require(len(v)==w and g['group']==previous+i,'order')
        require(g['wins']==sum(j['success']for j in v) and
                g['varying']==(len({q['actual_return'] for q in v})>1),'outcomes')
        require(all(j['steps']==len(j['commands']) and j['steps']>0 for j in v),'commands')
        delta=sum(j['steps']for j in v); norm=g['norms']
        require(len(norm)==g['applied'] and all(0<=a<math.inf for a in norm),'norms')
        require(g['max_grad']==max(norm,default=0.),'maximum')
        require(steps<bound,'overshoot past terminal group')
        steps+=delta;updates+=len(norm)
        require((steps,updates)==(g['commands'],g['updates']),'actual')
        require(len(g['adv'])==w*int(g['accepted']) and all(math.isfinite(a)for a in g['adv']),'advantages')
        pending+=len(g['adv'])
        flush=bool(pending and (pending>=n*w or steps>=bound))
        if flush:pending=0
        require(pending==g['pending'] and (flush or not norm),'flush')
        counts.update(flushes=flush,flush_no_grad=bool(flush and not any(norm)),
            no_current_signal_with_batch_gradient=bool(norm and any(norm) and not any(g['adv'])),
            signal_groups=bool(any(g['adv'])),unaccepted=not g['accepted'])
        kinds[g['kind']]+=1
        unit.update(groups=1,commands=delta,wins=g['wins'],updates=len(norm),accepted=g['accepted'],varying=g['varying'],
                    nonzero_advantages=sum(a!=0 for a in g['adv']),nonzero_updates=sum(a!=0 for a in norm))
    require(pending==0 and steps>=bound and r['end']['commands']==steps and r['end']['groups']==previous+unit['groups'] and r['end']['updates']==updates,'physical cut')
    return unit,kinds,counts,(False,previous+unit['groups'],steps,updates)
def marker(root,stage):
    f=root/'A'/stage/'contract.json'
    require(f.is_file()and read(f)['branch']==stage,'stage')
    md=read(f)
    require(md['unit']=='groups' and 'config' in md,stage)
    return md
def series(root,label,stages):
    last=None
    totals=collections.Counter()
    counters=(True,0,0,0)
    saved=b''; expected={}; family=collections.Counter()
    for stage,t in sorted(stages,key=lambda a:a[1]['budget']):
        proof,m,raw,d=tandem(root,stage)
        require(m['identity']==t and t['width']==t['config']['group'],'identity')
        if last is not None:require(t['parent']==last,'parent link')
        require(t['prefix']==sha(saved) and raw.startswith(saved),'continuity')
        unit,kinds,mode,counters=progress(counters,raw[len(saved):],m)
        sums=read(d/'extra.json')['stats']
        require(all(sums[k]==v for k,v in unit.items())and sums['kinds']==kinds,'independent sums')
        unit.update(mode);totals.update(unit);family.update(kinds)
        expected[stage]=dict(components=proof['parts'],semantic=proof['key'],parent=t['parent'],seed=t['seed'],registered=t['budget'],
            actual=m['end']['commands'],commands_over=m['end']['commands']-t['budget'],raw=sha(raw),state_bytes_sha256={
            a:read(next((root/a/stage).glob('gen-*/COMMIT')).parent/'receipt.json')['state'] for a in 'AB'},detail=unit)
        saved=raw;last=proof['key']
    require(totals['groups']==sum(family.values()),'issuance')
    return dict(blocks=expected,total=totals,counts=family,receipt=last)
def verify(folder):
    require(re.fullmatch('[a-zA-Z0-9_/-]+',folder) and not folder.startswith('/'),'bad root')
    root=X/folder
    require(root.resolve().is_relative_to(X) and (root/'registration.json').is_file(),'registration')
    tags=[]
    for arm in 'AB':
        tags.append({p.stem for p in (root/'sync'/arm).glob('*.json') if (root/arm/p.stem/'contract.json').is_file()})
    current=tags[0]&tags[1];branches=collections.defaultdict(list)
    for t in sorted(current):
        q=read(root/'A'/t/'contract.json')
        if q.get('unit')!='groups' or 'config' not in q:continue
        cm=marker(root,t)
        require(t.endswith('-'+str(cm['budget'])),'label')
        branches[t.rsplit('-',1)[0]].append((t,cm))
    require(branches,'no synchronized cuts')
    key=sha(pack([digest(root/'registration.json'),sorted(current)]))[:12]
    dest=OUT/folder/key
    refs={};totals=collections.Counter()
    for label,seq in sorted(branches.items()):
        report=series(root,label,seq)
        refs[label]=save(dest/(label+'.json'),report)
        totals.update(report['total'])
    book=dict(validator=digest(Path(__file__)),direct=digest(X/'proofsources112.py'),registration=digest(root/'registration.json'),stages=refs,
            totals=totals,thresholds=sum(map(len,branches.values())))
    save(dest/'verified.json',book)
    print(name(dest),len(branches),book['thresholds'],dict(totals),flush=True)
if __name__=='__main__':
    for folder in sys.argv[1:]:verify(folder)
