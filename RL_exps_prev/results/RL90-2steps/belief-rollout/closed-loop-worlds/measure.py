import argparse,hashlib,json,time
from core import HERE,SURVEY,load_native,inputs,draw,unpack,rollout,save
import numpy as np
def read(name):return json.loads((HERE/name).read_bytes())
def execute(args):
    cases=read('public.json');byid={c['id']:c for c in cases}
    if args.mode=='parity':
        old=load_native(SURVEY/'capacity_worlds.dll',False);out=[]
        for key in read('pilot-ids.json')[:8]:
            c=byid[key];v,h=unpack(c['obs']);full,stats,votes=draw(v,h,16,True)
            stem,stats4,_=draw(v,h,4);assert stem==full[:4]
            vv=np.zeros((6,9),np.float64);ss=np.zeros(7,np.int32)
            assert old.capacity_worlds(*inputs(v,h),vv.ctypes.data,ss.ctypes.data)==1
            assert np.array_equal(stats,ss) and np.array_equal(votes,vv)
            out.append(dict(id=key,accepted=len(full),stats=ss.tolist(),prefix=len(stem),sha=hashlib.sha256(vv.tobytes()).hexdigest()))
        save(HERE/'native-parity.json',out);print('parity passed',len(out));return
    if args.mode=='pilot':ids=read('pilot-ids.json');maximum=4
    else:
        plan=read('scale.json');ids=plan['ids'];maximum=plan['worlds']
    root=HERE/('pilot' if args.mode=='pilot' else 'predictions');root.mkdir(exist_ok=True)
    start=time.perf_counter()
    for i,key in enumerate(ids[args.offset::args.stride]):
        if args.mode=='pilot' and time.perf_counter()-start>=480:break
        dest=root/(key+'.json')
        if dest.exists():continue
        c=byid[key];v,h=unpack(c['obs'])
        ps=rollout(v,h,c['own'],c['alternative'],maximum)
        save(dest,dict(id=key,own=c['own'],alternative=c['alternative'],maximum=maximum,**ps))
        if i%8==0:print(key,i,round(time.perf_counter()-start,1),flush=True)
    print('finished',args.mode,args.offset,round(time.perf_counter()-start,2),flush=True)
def scale():
    cases=read('public.json');records=[json.loads(p.read_bytes()) for p in (HERE/'pilot').glob('*.json')]
    assert records
    # Include genuine measured parent startup (appears only once); avoid pessimism by accounting for it once.
    dur=np.array([r['seconds'] for r in records]);estimate=float(dur.mean()*len(cases)/60)
    maximum=4 if estimate<=45 else 2 if estimate/2<=60 else 1
    ids=[c['id'] for c in cases]
    if estimate*maximum/4>65:
        train=sorted((c for c in cases if c['split']=='train'),key=lambda c:hashlib.sha256(('model'+c['id']).encode()).digest())
        ids=[c['id'] for c in train[:300]]+[c['id'] for c in cases if c['split']=='held']
    report=dict(worlds=maximum,ids=ids,completed=len(records),seconds=dur.sum(),median_seconds=float(np.median(dur)),estimate_minutes_for_4=estimate,physical_ticks=sum(len(bytes.fromhex(t['actions'])) for r in records for w in r['worlds'] for t in w['traces']),accepted=sum(len(r['worlds']) for r in records))
    save(HERE/'scale.json',report);print({k:v for k,v in report.items() if k!='ids'},'target branches',len(ids))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pilot','scale','parity','full']);p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);args=p.parse_args()
    if args.mode=='scale':scale()
    else:execute(args)
