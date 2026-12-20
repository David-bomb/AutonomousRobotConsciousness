"""H-32. M1 single evaluation and restartable optimizer trace. No change to numerical kernels."""
from scope112 import *
import cutlist112,contextlib,base64,io,math,copy
import safeexec112 as guards,freeze112 as f,stream112 as s
from unittest.mock import patch
HERE=Path(__file__)
TEST=X/'checks/durable-freeze'/digest(HERE)[:10]
PROBE=X/'durableprobe112.py'
OLD_CHECK=f.checked_eval
OLD_MONITOR=f.record_steps
ORIG_COMMIT=s.commit
ORIG_OBTAIN=s.obtain
def verify_trace(res):
    meta,state,tape,extra=res
    t=meta['identity']
    require(t['branch']=='M1-1024' and t['width']==4 and t['budget']==1024 and t['unit']=='groups' and
            t['options']['parameter_mask']==[623] and t['parent']==t['options']['parent'],'M1 contract')
    require(sha(pack(extra))==meta['extra'] and 'optimizer_trace' in extra,'trace receipt')
    log=extra['optimizer_trace']
    rows=[json.loads(line)for line in tape.splitlines()]
    pos=0
    for row in rows:
        stop=pos+row['applied']
        require(stop==row['updates'] and stop<=len(log) and [v['norm'] for v in log[pos:stop]]==row['norms'],'batch steps')
        pos=stop
    require(0<pos==len(log)==meta['end']['updates']==2*len(rows) and log[-1]['net']==meta['weights'] and
            log[-1]['adam']==meta['parts']['adam']==f.fingerprint(state['adam']),'last update')
    previous=0.
    for i,step in enumerate(log,1):
        require(step['step']==i and step['before_m']==previous,'moment chain')
        require(all(math.isfinite(step[k]) and step[k]>=0 for k in ('m','v','delta','maximum','norm','moved','nonzero')),'numeric')
        require(all(len(step[k])==64 and bytes.fromhex(step[k]) for k in ('gradient','adam','net')),'fingerprints')
        previous=step['m']
    return log
def commit_with(log,folder,t,state,tape,details):
    enriched=dict(details,optimizer_trace=copy.deepcopy(log))
    staged=dict(identity=t,parts=dict(adam=f.fingerprint(state['adam'])),end=state['counters'],
                weights=f.initial_weights(state['net']),extra=sha(pack(enriched)))
    verify_trace((staged,state,tape,enriched))
    result=ORIG_COMMIT(folder,t,state,tape,enriched)
    require(log==verify_trace(result),'published trace')
    return result
def load_with(folder,t,required=True):
    res=ORIG_OBTAIN(folder,t,required)
    if res is not None:verify_trace(res)
    return res
def checked(folder,arm,k,res,reg,series,opened,extra=None):
    steps=verify_trace(res)
    require(not series['monitor'] or steps==series['monitor'],'RAM/COMMIT trace')
    return OLD_CHECK(folder,arm,k,res,reg,dict(series,monitor=steps),opened,extra)
def capture_dev(net,d,seal):
    payload={}
    def grab(p,data):
        require(p==d/'links.json','unexpected write')
        payload['links']=data
        return sha(pack(data))
    def arrays(p,x):
        require(p==d/'public.npz','unexpected arrays')
        buf=io.BytesIO()
        f.np.savez_compressed(buf,**x)
        payload['public']=base64.b64encode(buf.getvalue()).decode('ascii')
        return sha(buf.getvalue())
    with patch.multiple(f,save=grab,save_np=arrays):rides,frames=f.detail(net,None,d)
    return dict(seal=seal,rides=rides,frames=frames,**payload)
def bundle_bytes(data):
    raw=pack(data)
    return sha(raw).encode('ascii')+b'\n'+raw
def unpack_dev(data,seal):
    header,raw=data.split(b'\n',1)
    require(header==sha(raw).encode('ascii'),'dev checksum')
    cap=json.loads(raw)
    require(cap['seal']==seal,'freeze mismatch')
    frames,y,edges=cap['frames'],cap['rides'],cap['links']
    inputs=base64.b64decode(cap['public'],validate=True)
    require(sha(inputs)==frames['inputs'] and sha(pack(edges))==frames['indexes'],'frames receipt')
    require(len(y)==len(edges['tapes'])==100 and {r['name']for r in y}==set(edges['tapes']) and
            sum(r['steps']for r in y)==frames['steps'] and len(edges['cuts'])==frames['batches'] and
            edges['cuts'][-1]==frames['distinct'],'dev cardinality')
    require(all(len(edges['tapes'][r['name']])==r['steps']==len(r['commands']) for r in y),'tape length')
    return inputs,edges,y,frames
def durable_dev(net,d):
    seal=digest(d/'freeze.json');weights=f.net_digest(net)
    require(seal==read(d/'freeze-proof.json')['digest'] and read(d/'freeze.json')['weights']==weights,'sealed M1')
    body=d/'evaluation.bin';intent=d/'evaluation-start.json'
    if not body.is_file():
        require(not any((d/n).exists()for n in ('dev.json','links.json','public.npz','score.json','evaluation-start.json')),
                'unconfirmed evaluation, never rescore automatically')
        save(intent,dict(seal=seal,weights=weights))
        b=bundle_bytes(capture_dev(net,d,seal))
        unpack_dev(b,seal)
        save(body,b)
    require(read(intent)==dict(seal=seal,weights=weights),'wrong evaluation transaction')
    inputs,links,y,frames=unpack_dev(body.read_bytes(),seal)
    require(f.net_digest(net)==weights,'model drift')
    save(d/'public.npz',inputs);save(d/'links.json',links)
    stats=dict(wins=sum(r['success']for r in y),steps=sum(r['steps']for r in y),bumps=sum(r['bumps']for r in y),
               weights=weights,tape=save(d/'dev.json',y),frames=frames)
    save(d/'score.json',stats)
    save(d/'evaluation-proof.json',dict(seal=seal,score=digest(d/'score.json'),capsule=digest(body)))
    return stats
@contextlib.contextmanager
def hooks():
    holder=[]
    def monitor(original,steps):
        require(not holder,'nested M1')
        holder.append(steps)
        return OLD_MONITOR(original,steps)
    def commit(*args):return commit_with(holder[0],*args)
    with patch.multiple(f,checked_eval=checked,one_dev=durable_dev,record_steps=monitor),patch.multiple(s,commit=commit,obtain=load_with):
        yield
def confirm():
    f.validate()
    out=[]
    for arm in 'AB':
        d=f.CERT/arm
        m,st,tape,extra=f.source_receipt(f.pathspec('M1'),arm)
        log=verify_trace((m,st,tape,extra))
        require(read(d/'optimizer-audit.json')['trajectory']==log,'reported steps')
        proof=read(d/'evaluation-proof.json')
        require(proof==dict(seal=digest(d/'freeze.json'),score=digest(d/'score.json'),capsule=digest(d/'evaluation.bin')),'evaluation proof')
        inputs,links,y,frames=unpack_dev((d/'evaluation.bin').read_bytes(),proof['seal'])
        require(digest(d/'public.npz')==sha(inputs) and read(d/'links.json')==links and read(d/'dev.json')==y and
              read(d/'score.json')['frames']==frames,'read back')
        out.append(dict(proof=proof,trace=sha(pack(log)),steps=len(log)))
    require(out[0]==out[1],'arm mismatch')
    save(f.CERT/'durable.json',dict(verified=digest(f.CERT/'verified.json'),replay=digest(f.VER/'verified.json'),**out[0]))
def main(mode):
    proof=guards.proof(TEST)
    files=[HERE,PROBE,Path(cutlist112.__file__),proof]
    require(all(read(TEST/'registration.json')['source'][name(p)]==digest(p) for p in files[:-1]),'untested code')
    with guards.install(),patch.object(f,'CODE',[*f.CODE,*files]):
        if mode=='run':
            f.signs()
            require(all(read(f.CERT/'registration.json')['source'][name(p)]==digest(p)for p in [*files,*guards.inputs(),guards.proof(guards.TEST)]),'dispatch')
            guards.PAIR(HERE,f.CERT,[])
            confirm()
        elif mode=='validate':confirm()
        else:
            require(mode in ('A','B') and read(f.CERT/'registration.json')['source'][name(HERE)]==digest(HERE),'signed worker')
            with hooks():f.worker(mode)
if __name__=='__main__':main(sys.argv[1])
