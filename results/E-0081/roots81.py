"""One uniformly chosen distinct disagreement per new map, then common-continuation forks."""
from collections import Counter
import argparse
import multiprocessing as mp
import time
from data81 import *
from actor81 import BlindView,Encoder,MOVES,frozen
from scale81 import B,CAP,bits,block,calibrate,intervals,logits,value

def math_checks(out):
    examples=[];records=[]
    for i,(dg,da,g,a,s) in enumerate([(0.,.8,5,1,1),(0.,.8,1,5,1),(.1,-.7,1,5,-1),
                       (-6.,-5.8,2,1,1),(100.,100.5,4,0,1),(-99.,-99.5,4,7,-1),(0.,0.,1,2,1),
                       (.01,.01005,7,0,1)]):
        ids=np.asarray(sorted([g,a,3]) if 3 not in (g,a) else sorted([g,a]))
        d=np.zeros(8,np.float32);d[g]=dg;d[a]=da
        if 3 in ids:d[3]=da
        trace=intervals(d,g,ids,s);records.append((str(i),d,g,ids))
        if trace["band"]:
            low,high=trace["band"];start=max(0,low-64);end=min(bits(CAP),high+64)
            bb=np.arange(start,end+1,dtype=np.uint32)
            actual=[int(logits(d,g,ids,s*value(b)).argmax())!=g for b in bb]
            pred=np.zeros(len(bb),bool)
            for b,increment in trace["events"]:pred[bb>=b]=increment>0
            assert np.array_equal(actual,pred)
        assert logits(d,g,ids,0).argmax()==g
        examples.append(trace)
    # Duplicating observations makes some integer targets impossible; no splitting of ties.
    cal,curves,_=calibrate(records+records)
    for name in cal:assert all(n%2==0 for _,n in curves[name[0]])
    write(out/"float32-tests.json",dict(examples=examples,calibration=cal,curves=curves))
    return len(examples)

def collect(job):
    row,held=job;actor=Encoder();rng=np.random.default_rng(int.from_bytes(key(8102,row["name"])[:8],"little"))
    e=environment(row);moves=[];seen=set();count=0;chosen=None
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view);x,d,g,ids=actor.encode(v)
        if len(ids)>1 and v not in seen:
            seen.add(v);count+=1
            if int(rng.integers(count))==0:chosen=(v,clone(e),len(moves),x.copy(),d.copy(),g,ids.copy())
        moves.append(g);e.step(MOVES[g])
    base=outcome(e,moves);rec=dict(name=row["name"],family=row["family"],choices=count,base=base,root=None)
    if chosen is None:return rec,None
    v,source,step,x,d,g,ids=chosen
    with torch.no_grad():official=frozen()(torch.from_numpy(x))
    true_greedy=int(ids[(official[ids]/.8).softmax(-1).argmax().item()])
    assert np.array_equal(official.numpy(),logits(d,g,ids,1.)) and true_greedy==int(logits(d,g,ids,1.).argmax())
    root=dict(step=step,view=view_fields(v),ids=ids.tolist(),g=g,delta=d.tolist(),prefix=base["moves"][:step],original_greedy=true_greedy)
    rec["root"]=root
    if held:
        before=signature(source);rr=environment(row)
        for a in moves[:step]:rr.step(MOVES[a])
        if signature(rr)!=before:raise ValueError("Native prefix failed to restore exact root")
        branches={}
        for a in ids:
            child=clone(rr);tail=[int(a)];child.step(MOVES[a])
            while child.status is Status.RUNNING:
                j=actor.guard(BlindView.observe(child.view));tail.append(j);child.step(MOVES[j])
            branches[str(a)]=outcome(child,moves[:step]+tail)
            if signature(rr)!=before or signature(source)!=before:raise ValueError("Root changed after fork")
        if branches[str(g)]!=base:raise ValueError("Default branch differs from native episode")
        root["branches"]=branches
    return rec,x

def cold_check(row,rec):
    root=rec["root"];prefix=root["prefix"];checked=[]
    for a,ref in root["branches"].items():
        e=environment(row);model=Encoder();moves=[]
        for c in prefix:e.step(MOVES[int(c)]);moves.append(int(c))
        assert view_fields(BlindView.observe(e.view))==root["view"] or json.dumps(view_fields(BlindView.observe(e.view)),sort_keys=True)==json.dumps(root["view"],sort_keys=True)
        moves.append(int(a));e.step(MOVES[int(a)])
        while e.status is Status.RUNNING:
            j=model.guard(BlindView.observe(e.view));moves.append(j);e.step(MOVES[j])
        if outcome(e,moves)!=ref:raise ValueError("Cold branch replay differs")
        checked.append(int(a))
    return dict(name=row["name"],checked=checked)

def main(tag):
    out=begin(tag);setup();start=time.perf_counter()
    if tag=="M00":
        n=math_checks(out);sizes=split(out)
        write(out/"result.json",dict(examples=n,sections=sizes,split_sha=sha(out/"split.json"),seconds=time.perf_counter()-start))
        print("M00",sizes);return
    held=tag=="M02";rr=bank("H" if held else "C");features=[];names=[];records=[];example=None
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for i,(r,x) in enumerate(pool.imap(collect,[(row,held) for row in rr])):
            record(out/"maps.jsonl",r)
            if x is None:continue
            if example is None:example=(rr[i],r)
            k=r["root"];names.append(r["name"]);features.append(x);records.append((r["name"],np.array(k["delta"],np.float32),k["g"],np.array(k["ids"])))
    np.savez_compressed(out/"features.npz",names=np.asarray(names),x=np.stack(features))
    if not held:
        scales,curves,hist=calibrate(records)
        write(out/"scales.json",scales);write(out/"curves.json",curves);write(out/"thresholds.json",hist)
        settings=dict(C0=0.,C1=1.,**{k:v["c"] for k,v in scales.items()})
        for name,d,g,ids in records:
            row={}
            for label,c in settings.items():
                z=logits(d,g,ids,c)
                row[label]=dict(bits=z.view(np.uint32).tolist(),winner=int(z.argmax()),ties=np.flatnonzero(z==z.max()).tolist())
            record(out/"actual-logits.jsonl",dict(name=name,variants=row))
        write(out/"result.json",dict(n=len(rr),roots=len(records),scales=scales,seconds=time.perf_counter()-start))
    else:
        write(out/"cold-check.json",cold_check(*example))
        from compare81 import analyze
        analyze(out,start)
    print(tag,"maps",len(rr),"roots",len(records),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("M00","M01","M02"));main(p.parse_args().tag)
