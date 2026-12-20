"""L-01. Compare against E-0110 strict replays and separately against historical E-0103."""
from latefit112 import *
import latebase112,latefit112,collections
CHECKS=X/'checks/late-proof'/digest(Path(__file__))[:10]
def strict_ref(k,b):
    directory=history_config(k).parent;point=hpoint(k,b)
    if 'files' in point:
        f=directory/str(b)/'state.pt'
        require(digest(f)==point['files']['state.pt'],'offline ref')
        tape=None
    else:
        f,=[v for v in directory.glob('generations/*/state.pt') if digest(v)==point['state']]
        receipt=read(f.parent/'receipt.json')
        require(digest(f.parent/'receipt.json')==point['key']==(f.parent/'COMMIT').read_text('ascii').strip(),'commit')
        files=sorted(f.parent.parent.glob('*/groups.jsonl'))
        tape=[z for t in files if t.parent.name<=f.parent.name for z in lines(t)]
        require(len(tape)==point['end']['groups'],'group count')
    ref=torch.load(f,weights_only=True,map_location='cpu')
    require(all(fingerprint(ref[k])==v for k,v in point['parts'].items()),'historic content '+k)
    return ref,tape
def tensor_diff(a,b):
    require(set(a)==set(b),'parameters')
    changed={}
    for n,v in a.items():
        w=b[n]
        require(v.shape==w.shape and v.dtype==w.dtype,'metadata '+n)
        if not torch.equal(v,w):changed[n]=dict(n=int((v!=w).sum()),maximum=float((v.double()-w.double()).abs().max()))
    return changed
def check_history_full(k,res,draws=None):
    m,st,tape,info=res;b=m['identity']['budget'];ref=hpoint(k,b)
    prior,log=strict_ref(k,b)
    data=dict(history=digest(history_config(k).parent/'closed.json'),states={field:m['parts'][field]==ref['parts'][field] for field in ('net','adam')},
              draws=draws,weights=m['weights'],mismatch=tensor_diff(st['net'],prior['net']),net_exact=initial_weights(prior['net'])==m['weights'],
              wrappers=[type(a['net']).__name__ for a in (st,prior)],draw_ok=(ref['files']['draws.bin']==draws) if draws is not None else None)
    if log is not None:
        cur=[json.loads(l) for l in tape.splitlines()]
        require(len(cur)==len(log),'group count')
        data['tape_changes']=dict(Counter(f for r,s in zip(cur,log,strict=True) for f in s if r.get(f)!=s[f]))
        data['queue_changes']=[n for n in prior['queue'] if n not in st['queue'] or fingerprint(st['queue'][n])!=fingerprint(prior['queue'][n])]
        data['queue_fields']=[sorted(x['queue']) for x in [prior,st]]
        data['rng_changes']=[]
        for n,v in prior['rng'].items():
            old=st['rng']['random' if n=='shuffle' else n]
            if n=='numpy':old=(old[0],old[1].tolist(),*old[2:])
            if fingerprint(old)!=fingerprint(v):data['rng_changes'].append(n)
        data['end']=all(st['counters'][field]==v for field,v in ref['end'].items())
        data['history_state']=fingerprint(prior['history'])==m['parts']['history']
        if data['queue_changes']:
            data['queue_diagnostic']={n:[str(v.get(n))[:180] for v in [prior['queue'],st['queue']]] for n in data['queue_changes']}
    if b==schedule()[k]['thresholds'][-1]:
        data['archival_mismatch']=tensor_diff(st['net'],archival(k))
        data['archival_weight']=initial_weights(archival(k))
    target=CHECKS/k/str(b)
    save(target/'comparison.json',data)
    print(k,b,'E110',data['net_exact'],data['states']['adam'],'E103 | tensors changed |',len(data.get('archival_mismatch',{})),
          'other',data.get('tape_changes'),data.get('queue_changes'),data.get('rng_changes'),flush=True)
    require(not data['mismatch'] and data['net_exact'] and data['states']['adam'],'strict numerical difference')
    require(data['draw_ok']!=False,'indices')
    if log is not None:require(data['end'] and data['history_state'] and not any(data.get(t) for t in ('tape_changes','queue_changes','rng_changes')),'strict state')
    return data
def entry(k):
    save(CHECKS/k/'registration.json',dict(validator=digest(Path(__file__)),online=digest(Path(latebase112.__file__)),offline=digest(Path(latefit112.__file__)),
        ref=digest(history_config(k).parent/'closed.json'),config=digest(history_config(k)),plan=digest(LPLAN/'schedule.json')))
    with patch.object(latebase112,'check_history',check_history_full),patch.object(latefit112,'check_history',check_history_full):
        if 'settings' in schedule()[k]:control_online(k)
        else:training_control(k)
if __name__=='__main__':
    for k in sys.argv[1].split(','):entry(k)
