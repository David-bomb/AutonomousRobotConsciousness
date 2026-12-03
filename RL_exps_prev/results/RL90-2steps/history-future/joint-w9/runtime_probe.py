"""One clean interpreter per runtime arm, recording all opened runtime dependencies and native loads."""
import os,sys,time,hashlib,json
from pathlib import Path
DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom')).resolve();seen=set()
def opened(event,params):
    if event not in ('open','ctypes.dlopen') or not params or not isinstance(params[0],(str,bytes)):return
    p=Path(os.fsdecode(params[0]))
    if p.is_absolute() and p.is_relative_to(DIP) and p.suffix.lower() in {'.pyc','.py','.dll','.pt','.npz','.bin','.json'}:
        if p.suffix=='.pyc':
            if p.parent.name=='__pycache__':p=p.parent.parent/(p.name.split('.')[0]+'.py')
        seen.add(p)
sys.addaudithook(opened)
from banks import P,write,sha
import joint_model as J
def main(mode):
    assert mode in ('old','joint-H24','strict-H1','raw-H24','wave9')
    rows=[json.loads(f.read_bytes()) for f in (P/'historical').glob('*.json')];assert len(rows)==129
    rows.sort(key=lambda r:hashlib.sha256(('latency v1 '+r['geometry']+r['id']).encode()).digest())
    blob=json.dumps(dict(mode=mode,width=4,threshold=.5)).encode();times=[]
    for r in rows[:20]:
        v,old=J.core.unpack(r['obs']);model=J.load(blob);model.previous=old
        wall=time.perf_counter();cpu=time.process_time();q=model.scores(v)
        times.append(dict(id=r['id'],wall=time.perf_counter()-wall,cpu=time.process_time()-cpu,action=int(q.argmax())))
        assert times[-1]['action']==r['prediction']['actions']['4'][mode]
    dependencies={p.relative_to(DIP).as_posix():sha(p) for p in sorted(seen) if p.exists() and ('venv' not in p.relative_to(DIP).parts)}
    write(P/('runtime-'+mode+'.json'),dict(mode=mode,observations=times,files=dependencies,
       method='Independent interpreter for each mode. Timer includes the public scores call; first observation includes lazy model initialisation. Prior real gauges are restored from each historical snapshot.'))
    print(mode,sum(r['wall'] for r in times),len(dependencies),flush=True)
if __name__=='__main__':main(sys.argv[1])
