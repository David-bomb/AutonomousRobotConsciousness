"""Audit explicit reads on completed workers. Do not follow arbitrary paths in logs."""
from scope112 import *
import collections
WHERE=X/'checks/openings'/digest(Path(__file__))[:10]
ROOT=name(X)+'/'
PLAIN={'results/E-0018/data/dev.jsonl','results/E-0093/data/train.jsonl','results/E-0095/data/manifest.json',
       'results/E-0095/data/train.jsonl','results/E-0096/train.jsonl','results/E-0099/train.json',
       'results/E-0100/training-bank.json'}
def classify(src,s):
    require(isinstance(src,str)and src==src.replace('\\','/')and '..'not in src and permitted(D/src),'scope')
    if src in PLAIN:return 'dev' if '/dev.' in src else 'base'
    require(src.startswith(ROOT),'unclassified external '+src)
    bits=src[len(ROOT):].split('/')
    reject={'archive-v1','archive-evidence','archive-sources','archive-versions','historic-teachers','historical-experience'}
    require(not reject.intersection(bits),'prior model or historical material')
    peer='BA'[s=='B']
    if 'sync' in bits:
        require(bits[-3]=='sync' and bits[-2]in ('A','B') and bits[-1].endswith('.json')and not {s,peer}.intersection(bits[:-3]),'sync path')
        return 'receipt'
    require(peer not in bits,'other arm '+src)
    if s in bits:
        if bits[-1]=='state.pt':return 'state'
        if bits[-1]=='tape.bin':return 'tape'
        return 'own'
    if bits==['checks','training-ids.json']:return 'train ids'
    if bits==['archive-v1','seal.json']:return 'reference'
    if bits[-1] in ('verified.json','registration.json','resolved.json'):return 'binding'
    raise ValueError('review shared input '+src)
def normal(src,arm):
    q=src.split('/')
    return '/'.join('{gen}' if re.fullmatch('gen-[a-f0-9]{32}',s)else '{arm}'if s==arm and q[i-1]!='sync'else s for i,s in enumerate(q))
def captures(p):
    seq=[x for mask in ['reads/*.json','read-set.json','reads.json','input-*.json','reads-*.json']for x in p.glob(mask)]
    return {f.relative_to(p).as_posix():read(f) for f in seq}
def assess(d,partial):
    p=X/d
    require(p.resolve().is_relative_to(X)and (p/'registration.json').is_file(),'explicit worker')
    reg=digest(p/'registration.json')
    if not partial:
        end=read(p/'verified.json')
        require(end['registration']==reg and read(p/'A/done.json')==read(p/'B/done.json')==end,'unconfirmed '+d)
    records={s:captures(p/s)for s in 'AB'}
    if d in ('early','ppo'):
        require(not partial,'early')
        records={s:{'done':read(p/s/'done.json')['inputs']}for s in 'AB'}
    keys=sorted(set(records['A'])&set(records['B']))
    require(keys and (partial or len(keys)==len(records['A'])==len(records['B'])),'required read records '+d)
    stats=collections.Counter();refs={};single={}
    for k in keys:
        left,right=[records[s][k]for s in 'AB']
        require(all(type(l)==list and all(isinstance(v,str) for v in l)for l in (left,right)),'read set')
        checks=[]
        for arm,ls in zip('AB',[left,right]):
            counter=collections.Counter(classify(v,arm)for v in ls)
            diag=sorted(normal(v,arm)for v in ls if classify(v,arm)!='receipt')
            checks.append((counter,diag))
            for v in ls:
                cat=classify(v,arm)
                if cat not in ('receipt','tape','state','own'):single[v]=cat
        require(checks[0][1]==checks[1][1],'unequal actual reads '+d+'/'+k)
        refs[k]=dict(digests=[sha(pack(l))for l in [left,right]],common=sha(pack(checks[0][1])),counts=[i[0] for i in checks])
        stats.update(checks[0][0])
    unique=collections.Counter(classify(v,'A')for v in set(y for k in keys for y in records['A'][k]))
    result=dict(stage=d,registration=reg,partial=partial,A_observed=stats,unique_A=unique,shared=single,reads=refs)
    path=WHERE/'workers'/d/(sha(pack(result))[:14]+'.json')
    save(path,result)
    return dict(file=name(path),sha256=digest(path),comparisons=len(keys),unique_A=unique)
def negative():
    outcomes={}
    for arm in 'AB':
        peer='A'if arm=='B'else'B'
        for path in ('head/'+peer+'/t/state.pt','head/'+peer+'/t/extra.json','head/sync/'+peer+'/state.pt',
               'head/'+arm+'/../'+peer+'/t/tape.bin','archive-v1/fake.pt','checks/unverified-net.pt','unlisted.tensor'):
            try:classify(ROOT+path,arm)
            except ValueError as exc:outcomes[arm+' '+path]=str(exc)
            else:raise ValueError('unrejected input')
    return outcomes
def run(seq):
    require(seq and all(re.fullmatch(r'[A-Za-z0-9/_-]+\+?',v)for v in seq),'only named workers')
    faults=negative()
    out={};cnt=collections.Counter()
    for word in seq:
        v=assess(word.rstrip('+'),word.endswith('+'))
        out[word]=v;cnt.update(v['unique_A'])
        print(word,v['comparisons'],v['unique_A'],flush=True)
    total=dict(validator=digest(Path(__file__)),reports=out,injected=faults,counts=cnt,
       scope='Declared file observations inside worker hook, compare names ignoring generation UUID and sender of public receipts. Excludes startup reads before installation. Payload and numerical equality require their own checks.')
    path=WHERE/('record-'+sha(pack(total))[:12]+'.json')
    save(path,total)
    print(name(path),cnt)
if __name__=='__main__':run(sys.argv[1:])
