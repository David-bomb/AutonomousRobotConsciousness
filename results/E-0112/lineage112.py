"""Trace external empirical inputs through each pair's own logs.
This is a root-by-root read census, not proof of gradient causality or a sandbox.
"""
from scope112 import *
import access112 as rules
import collections,functools
HERE=Path(__file__)
OUT=X/'checks/read-ancestry'/digest(HERE)[:10]
CONTROL=X/'checks/control-inputs'/digest(X/'controlread112.py')[:10]
PREFIX=name(X)+'/'
SAFE=re.compile(r'[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*')
CONTROL_NAMES={'cross/W0','cross/A00','cross/A01','cross/A10','nominal-effect/offline/A0P','nominal-effect/offline/AP0'}
BLOCKS={'archive-v1','archive-supplement','archive-versions','archive-evidence','archive-sources','archive-source-history',
        'audit-source-history','historic-teachers','historical-experience','checks','numeric','local','numerical-end'}
def approved(n):
    require(SAFE.fullmatch(n)and not BLOCKS.intersection(n.split('/'))and not {'A','B','sync'}.intersection(n.split('/')),'wrong worker '+n)
def decode(path,who,data):
    if path in rules.PLAIN:return 'train-dev',path
    if path in data:
        require(path.startswith(PREFIX+'historical-experience/') and path.endswith(('.npz','bank.json','verified.json','registration.json')),'old data class')
        return 'prior-bank',path
    if path==PREFIX+'checks/training-ids.json':return 'train-spec',path
    cat=rules.classify(path,who)
    fields=path[len(PREFIX):].split('/')
    if cat=='receipt':
        n='/'.join(fields[:-3])
        approved(n)
        return 'sync',n
    if cat=='binding':
        n='/'.join(fields[:-1]);approved(n)
        return 'identity',n
    require(cat in ('own','state','tape') and fields.count(who)==1,'unclassified '+path)
    n='/'.join(fields[:fields.index(who)]);approved(n)
    return 'material',n
def traps():
    rejects={}
    for s in 'AB':
        peer='B'if s=='A'else 'A'
        for f in ('archive-supplement/'+s+'/state.pt','archive-v1/registration.json','archive-evidence/verified.json',
                  'checks/old/'+s+'/state.pt','head/'+peer+'/state.pt','head/'+s+'/../'+peer+'/net.pt',
                  'head/sync/'+peer+'/state.pt','historical-experience/native/001.npz','head/unknown.pt'):
            try:decode(PREFIX+f,s,{})
            except ValueError as ex:rejects[s+'/'+f]=str(ex)
            else:raise ValueError('not rejected '+f)
    return rejects
def inspect(key,partial):
    approved(key)
    root=X/key
    reg=digest(root/'registration.json')
    skip=key=='roads/endpoint-bank'
    if skip:
        require(not (root/'verified.json').exists() and digest(root/'STOP')==read(X/'roads/endpoint/registration.json')['spec']['refusal'],'wrong refusal')
    if not partial:
        a,b=[read(root/s/'done.json')for s in 'AB']
        require(a==b and a['registration']==reg and (skip or a==read(root/'verified.json')),'unsealed source '+key)
    old={}
    if key in CONTROL_NAMES:
        p=read(CONTROL/key/'verified.json')
        require(p['code']==digest(X/'controlread112.py') and digest(D/p['report']['file'])==p['report']['sha256'],'control proof')
        old=p['inputs']
    inputs={s:rules.captures(root/s)for s in 'AB'}
    if key in ('early','ppo'):inputs={s:{'done':read(root/s/'done.json')['inputs']}for s in 'AB'}
    shared=set(inputs['A'])&set(inputs['B'])
    require(shared and (partial or len(shared)==len(inputs['A'])==len(inputs['B'])),'read logs '+key)
    sides={};index=collections.defaultdict(dict);edges=collections.defaultdict(set)
    for s in 'AB':
        paths=sorted({v for f in shared for v in inputs[s][f]})
        norm=[]
        for path in paths:
            mode,owner=decode(path,s,old)
            p=D/path;require(p.resolve()==p and p.is_file(),'missing observation '+path)
            if path in old:require(digest(p)==old[path],'changed control')
            if mode=='sync':
                a,b=[X/owner/'sync'/l/p.name for l in 'AB']
                require(digest(a)==digest(b),'disagreement '+path)
            else:norm.append(rules.normal(path,s))
            if mode in ('material','sync','identity')and owner!=key:edges[owner].add(mode)
            index[path][s]=digest(p)
        require(not old or set(paths)>=set(old),'control body')
        sides[s]=sorted(norm)
    require(sides['A']==sides['B'],'not paired '+key)
    # Independent registration of the source data. No body is read through an unrecognized external reference.
    originals=read(X/'early/registration.json')['data']
    for path in set(index)&rules.PLAIN:require(set(index[path].values())=={originals[path]},'changed base')
    data=dict(root=key,registration=reg,complete=not partial,refusal=skip,observations=sorted(shared),external=index,
        peers={f:sorted(v)for f,v in sorted(edges.items())},archive_inputs=sorted(old),normalized=sha(pack(sides['A'])))
    return data
def collect(args):
    traps_=traps()
    seen={};active=set();graph={}
    def visit(k,partial=False):
        if k in graph:
            require(not (not graph[k]['complete']and not partial),'unfinished parent')
            return graph[k]
        require(k not in active,'cycle '+k)
        active.add(k)
        obs=inspect(k,partial)
        labels=set()
        if obs['refusal']:labels.add('conditional-endpoint')
        if obs['archive_inputs']:labels.add('prior-bank')
        if k=='extra-coverage':labels.add('extended-coverage')
        if k in ('early','ppo'):labels.add('regenerated-root')
        bodies=[]
        for parent,links in obs['peers'].items():
            if 'material'not in links:continue
            val=visit(parent)
            bodies.append(parent)
            labels.update(val['flags'])
        active.remove(k)
        if k in ('early','ppo'):require(not bodies and not obs['archive_inputs'],'base has a donor')
        record=OUT/'nodes'/k/(sha(pack(obs))[:14]+'.json')
        cert=save(record,obs)
        graph[k]=dict(file=name(record),hash=cert,from_workers=bodies,flags=sorted(labels),complete=not partial,
                observations=len(obs['observations']),material_files=len(obs['external']))
        return graph[k]
    for v in args:
        partial=v.endswith('+');word=v.rstrip('+')
        summary=visit(word,partial)
        expect=word.startswith(('online/A0','online/W0','online/A10','nominal-effect/online/A0'))or word in CONTROL_NAMES
        require(('prior-bank'in summary['flags'])==expect,'unexpected empirical control ancestry '+v)
        seen[word]=summary['flags']
    report=dict(check=digest(HERE),dependency=digest(X/'access112.py'),rejected=traps_,endpoints=seen,nodes=graph,
         scope='All observed read paths external to each arm after the recording hook, materials at worker granularity. Metadata and peer checks are not training examples. Root = launch from regenerated inputs. Flags are possible transitive exposure, not proven selection, gradient effect or a performance claim.')
    dest=OUT/(sha(pack(report))[:16]+'.json')
    save(dest,report)
    print(name(dest),len(graph),'workers',len(traps_),'negative controls',dict(collections.Counter(tuple(v)for v in seen.values())),flush=True)
if __name__=='__main__':collect(sys.argv[1:])
