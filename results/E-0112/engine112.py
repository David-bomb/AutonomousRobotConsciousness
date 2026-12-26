"""Deterministic runtime and a single, authenticated publisher for audit E-0112."""
from scope112 import *
import io,random,uuid,zipfile,shutil,functools,collections
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path[:0]=[str(X),str(e(105)),str(e(102)),str(e(106))]
import torch,numpy as np
from cuda_profile import profile,require_strict,fingerprint
from generations import encode
from paired_curriculum import course
from runtime import encode as observation
from policy_impl import batch,Navigator
from block_restore import initial_weights
import learning
def setup(seed=95002):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    require_strict(torch)
    require(torch.cuda.is_available() and __debug__,'strict debug CUDA required')
    learning.SEED=seed
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def pin(root,spec,files):
    return save(root/'registration.json',dict(spec=spec,source={name(p):digest(p) for p in files}))
def verify_archive():
    s=read(A/'seal.json')
    require(digest(A/'manifest.json')==s['manifest'],'manifest')
    return read(A/'manifest.json')['files']
def seal_code(files):
    return {name(p):digest(p) for p in files}
def fresh_only(root,inputs):
    # Positive file list. Record every actual read, including a failed policy load.
    inputs={p if isinstance(p,Path) else D/p for p in inputs}
    opened=set()
    def allow(event,args):
        if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(bytes,str)):return
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(D) or p.is_relative_to(root) or p.is_relative_to(root.parent/'sync'/root.name):return
        if p.suffix.lower() in ('.py','.pyc','.pyd','.dll') or not p.is_relative_to(R):return
        if event!='open' and p in (R,*[a.parent for a in inputs]):return
        if p not in inputs:raise PermissionError('unregistered input '+name(p))
        opened.add(name(p))
    sys.addaudithook(allow)
    return opened
def lines(p):return [json.loads(b) for b in p.read_bytes().splitlines()]
def net_digest(net):return initial_weights(net.state_dict())
def tensor_tree(d):
    if isinstance(d,dict):return {k:tensor_tree(v) for k,v in d.items()}
    if isinstance(d,list):return [tensor_tree(v) for v in d]
    if isinstance(d,tuple):return tuple(tensor_tree(v) for v in d)
    if isinstance(d,np.ndarray):return torch.from_numpy(d.copy())
    if isinstance(d,torch.Tensor):return d.detach().cpu().clone()
    if isinstance(d,np.generic):return d.item()
    return d
def globals_rng():
    return dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),python=random.getstate(),
                numpy=tensor_tree(np.random.get_state()))
def apply_rng(g):
    torch.set_rng_state(g['cpu']);torch.cuda.set_rng_state(g['gpu']);random.setstate(g['python'])
    n=list(g['numpy']);n[1]=n[1].numpy();np.random.set_state(tuple(n))
def capture(learner):
    return tensor_tree(dict(net=learner.net.state_dict(),adam=learner.optim.state_dict(),
        rng=dict(random=learner.rng.getstate(),**globals_rng()),counters={
        k:getattr(learner,k) for k in ('commands','updates','last_loss','baseline','credit','cursor')}))
def apply(learner,state,weights_only=False):
    learner.net.load_state_dict(state['net'],strict=True)
    if weights_only:
        require(not learner.optim.state and not learner.updates and not learner.commands,'expected fresh')
        return
    learner.optim.load_state_dict(state['adam'])
    learner.rng.setstate(state['rng']['random']);apply_rng(state['rng'])
    for k,v in state['counters'].items():setattr(learner,k,v)
    require(fingerprint(capture(learner))==fingerprint({k:state[k] for k in ('net','adam','rng','counters')}),'loaded state')
def queue_of(deck):
    return dict(i=deck.i,rng=deck.rng.getstate(),queues={k:[r['name'] for r in v] for k,v in deck.queues.items()},
        short=[r['name'] for r in getattr(deck,'short_queue',[])],used_short=getattr(deck,'used_short',0),
        weak=getattr(deck,'weak',{}),retries=getattr(deck,'retries',[]))
STATE={'net','adam','rng','queue','history','counters'}
def check_tape(raw,meta,state):
    require(set(state)==STATE and meta['end']==state['counters'],'components')
    require(meta['unit'] in ('commands','updates','transform','fixture','groups'),'unknown unit')
    require(type(meta['budget'])==int and meta['budget']>=0,'budget')
    if meta['unit']=='commands':
        rows=[json.loads(line) for line in raw.splitlines()]
        require(raw.endswith(b'\n') and rows,'incomplete')
        steps=sum(r['steps'] for r in rows)
        require(steps>=meta['budget'] and steps==state['counters']['commands']-meta['start']['commands'],'step budget')
        require(all(len(r['commands'])==r['steps']>0 and not set(r['commands'])-set('01234567') and
                bool(r['success'])==(r['status']=='SUCCESS') for r in rows),'bad commands')
        require(len(rows)==state['queue']['i']*meta['width'],'draws')
        require(set(meta['current'])<={r['name'] for r in rows},'coverage')
        require(state['counters']['updates']>meta['start']['updates'],'no update')
        if meta['width']>1:
            groups=collections.defaultdict(list)
            for r in rows:groups[r['grpo_group']].append(r['grpo_member'])
            require(len(groups)==state['queue']['i'] and all(sorted(m)==list(range(meta['width'])) for m in groups.values()),'group members')
    elif meta['unit']=='updates':
        require(state['counters']['updates']==meta['budget'],'incorrect updates')
    elif meta['unit']=='groups':
        require(raw.endswith(b'\n'),'incomplete groups')
        c=g=u=0
        for line in raw.splitlines():
            row=json.loads(line)
            g+=1
            require(c<meta['budget'] and row['group']==g and row['updates']>=u and len(row['rides'])==meta['width'],'group counters')
            for r in row['rides']:
                require(r['steps']==len(r['commands'])>0 and not set(r['commands'])-set('01234567') and
                        bool(r['success'])==(r['status']=='SUCCESS'),'ride')
                c+=r['steps']
            require(row['commands']==c and row['wins']==sum(r['success'] for r in row['rides']),'group record')
            u=row['updates']
        require(c>=meta['budget'] and (c,g,u)==tuple(state['counters'][k] for k in ('commands','groups','updates')) and state['queue']['i']==g,'group tape')
def publish(root,ident,state,tape,extra=None,interrupt=None):
    """The unit of restart is the entire closed block. Partial waves are never loaded."""
    require(isinstance(tape,bytes),'bytes')
    require(shutil.disk_usage(D).free>1_000_000_000,'disk space')
    root.mkdir(exist_ok=True,parents=True)
    row=dict(ident,end=state['counters'])
    check_tape(tape,row,state)
    parts={k:fingerprint(v) for k,v in state.items()}
    raw=encode(state)
    folder=root/('gen-'+uuid.uuid4().hex)
    folder.mkdir()
    def write(n,b):
        h=save(folder/n,b)
        if interrupt==n:raise InterruptedError(n)
        return h
    meta=dict(identity=ident,end=state['counters'],parts=parts,weights=initial_weights(state['net']),
              tape=write('tape.bin',tape),state=write('state.pt',raw),extra=write('extra.json',extra or {}))
    meta['semantic']=sha(pack({k:v for k,v in meta.items() if k!='state'}))
    key=write('receipt.json',meta)
    load_one(folder,ident,key)
    write('COMMIT',key.encode())
    return meta
def load_one(folder,ident,key=None):
    if key is None:key=(folder/'COMMIT').read_text('ascii')
    raw=(folder/'receipt.json').read_bytes()
    require(sha(raw)==key,'receipt hash')
    meta=json.loads(raw)
    require(meta['identity']==ident,'identity, parent or budget')
    require(meta['semantic']==sha(pack({k:v for k,v in meta.items() if k not in ('state','semantic')})),'binding')
    state_raw=(folder/'state.pt').read_bytes();tape=(folder/'tape.bin').read_bytes()
    require(sha(state_raw)==meta['state'] and sha(tape)==meta['tape'] and digest(folder/'extra.json')==meta['extra'],'body digest')
    with zipfile.ZipFile(io.BytesIO(state_raw)) as z:require(z.testzip() is None,'state CRC')
    state=torch.load(io.BytesIO(state_raw),map_location='cpu',weights_only=True)
    require(meta['parts']=={k:fingerprint(v) for k,v in state.items()} and meta['weights']==initial_weights(state['net']),'component digest')
    check_tape(tape,dict(ident,end=meta['end']),state)
    return meta,state,tape,read(folder/'extra.json')
def load(root,ident,required=True):
    ok=[]; bad=[]
    for p in sorted(root.glob('gen-*')):
        if not (p/'COMMIT').is_file():continue
        try:ok.append(load_one(p,ident))
        except (ValueError,OSError,EOFError,KeyError,TypeError,RuntimeError,zipfile.BadZipFile) as ex:bad.append([p.name,str(ex)])
    if len(ok)>1:raise ValueError('ambiguous generation '+str(root))
    if ok:return ok[0]
    if required:raise ValueError(f'no confirmed state {root} {bad}')
    if bad:print('rejected',bad,flush=True)
    return None
def prefix(steps):
    out=[]
    for root,ident in steps:
        if out and ident['parent']!=out[-1][0]['semantic']:break
        row=load(root,ident,False)
        if row is None:break
        out.append(row)
    return out
def one(root):
    # For reports only. Consumers recompute registration, budget and parent independently.
    valid=[]
    for p in root.glob('gen-*'):
        if (p/'COMMIT').exists():
            try:valid.append(load_one(p,read(p/'receipt.json')['identity']))
            except (OSError,ValueError,KeyError):pass
    require(len(valid)==1,'missing or ambiguous '+str(root))
    return valid[0]
