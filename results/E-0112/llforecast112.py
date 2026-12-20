"""M-33. A pretraining reconstruction of both schedules in local task coordinates, including discarded positions."""
from scope112 import *
import cutlist112
import collections, numpy as np
import llprop112 as fit,drawproof112 as draw
ENTRY=Path(__file__);BASE=X/'checks/llds-transfer-schedule'/digest(ENTRY)[:10]
def matrix(a):return sha(np.asarray(a,dtype='<i8').tobytes())
def stream(settings,goal,home):
    sig,fams,edge,items=draw.bank(home,'native')
    require(settings['file']==sig and settings['states']==edge[-1],'signature')
    g=np.random.default_rng(95002)
    choices=[np.array([i for _,i in fams[f]],dtype='int64')for f in sorted(fams)]
    parents=goal[1];gedge=goal[2];clusters=[]
    for f in sorted(parents):
        by=collections.defaultdict(list)
        for parent,i in parents[f]:by[parent].append(i)
        clusters.append([by[p]for p in sorted(by)])
    def get(z):
        family=g.integers(len(choices),size=96);t=np.empty(96,dtype='<i8')
        for k,options in enumerate(choices):
            loc=np.flatnonzero(family==k)
            t[loc]=options[g.integers(len(options),size=len(loc))]
        code=t*8+g.integers(8,size=96)
        raw=g.integers(edge[code],edge[code+1])
        if not z:return raw,raw
        r=draw.aux(raw,b'E103-goals');q=[]
        for f in r.integers(len(clusters),size=48):
            p=clusters[f];pp=p[r.integers(len(p))]
            q.append(pp[r.integers(len(pp))])
        cg=np.array(q)*8+r.integers(8,size=48)
        sel=r.integers(gedge[cg],gedge[cg+1])
        result=raw.copy();result[48:]=edge[-1]+sel
        return raw,result
    return get,g,edge,items
def count(a):return int(np.count_nonzero(a))
def earliest(mask,start):
    pos=np.flatnonzero(mask)
    return dict(step=start+1+int(pos[0]//mask.shape[1]),slot=int(pos[0]%mask.shape[1]))if len(pos)else None
def analyze(v,w,arm,key,info):
    start=0 if key=='W1'else 8192;probes=[]
    draws=[[],[]];source=[[],[]]
    for m,s,t,x in fit.offline_tape(fit.prior('offline',key),arm,key):
        row=[]
        for i,(make,g,edge,items)in enumerate((v,w)):
            u,a=map(np.asarray,zip(*(make(key=='A11')for _ in range(len(t)))))
            if not i:require(np.array_equal(x,a)and g.bit_generator.state==s['queue']['pcg'],'original draw stream')
            source[i].append(u);draws[i].append(a)
            row.append(dict(issued=matrix(a),raw=matrix(u),pcg=sha(pack(g.bit_generator.state))))
        probes.append(dict(budget=t[-1]['step'],old=row[0],new=row[1]))
    a,b=map(np.concatenate,draws);z,y=map(np.concatenate,source)
    edge=v[2];new=w[2]
    require(v[3]==w[3],'same task order')
    n=48 if key=='A11'else 96
    def pos(x,edge):
        labels=np.searchsorted(edge,x,side='right')-1
        return labels,x-edge[labels]
    old,p=pos(a[:,:n],edge);current,q=pos(b[:,:n],new)
    paths={};masks=[]
    for t,r in info['patches'].items():
        h=r['position'];require(v[3][h][0]==t,'task order')
        hits=[]
        for mat in (old,current):
            take=mat//8==h;hits.append(dict(exposed=count(take),by_orientation=np.bincount(mat[take]%8,minlength=8).tolist(),
                  updates=count(take.any(axis=1)),first=earliest(take,start)))
        paths[t]=dict(name=r['name'],old=hits[0],new=hits[1]);masks.append((old//8==h)|(current//8==h))
    altered=masks[0]|masks[1]
    result=dict(sites=probes,raw_draws=z.size,raw_different=count(z!=y),native=old.size,changed_task=count(old//8!=current//8),
        changed_orientation=count(old%8!=current%8),local_position=count(p!=q),unrelated=count(((old!=current)|(p!=q))&~altered),
        affected=count(altered),first=earliest(altered,start),paths=paths,pcg_equal=[v['old']['pcg']==v['new']['pcg']for v in probes])
    if key=='A11':
        i=a[:,48:]-edge[-1];j=b[:,48:]-new[-1]
        alt=b.copy();alt[:,48:]=new[-1]+i
        result.update(goals=i.size,changed_goal=count(i!=j),changed_batches=count((i!=j).any(axis=1)),first_goal=earliest(i!=j,start),
               only_discarded=count(((z[:,:48]==y[:,:48]).all(axis=1))&((z[:,48:]!=y[:,48:]).any(axis=1))),
               fixed_hash=matrix(alt),old_goals=matrix(i),new_goals=matrix(j))
    print(key,{k:v for k,v in result.items() if k not in ('sites','paths')},flush=True)
    return result
def run():
    fit.tx.torch.set_num_threads(1)
    info=fit.data.verified();arm='A'
    files=[ENTRY,fit.ENTRY,fit.data.ENTRY,fit.PROOF,fit.data.MAN,Path(draw.__file__),Path(cutlist112.__file__)]
    r=save(BASE/'registration.json',dict(inputs={name(q):digest(q)for q in files},seed=95002,
         method='CPU reconstruction without policy outputs. Compare all recorded positions before any new fit.'))
    goal=draw.bank(fit.tx.PACKED/arm,'goal');require(goal[0]==info['goal']['file'],'goal file')
    v=stream(info['reference'],goal,fit.tx.PACKED/arm);w=stream(info['native'],goal,fit.data.BASE/'bank'/arm)
    out={k:analyze(v,w,arm,k,info)for k in ('W1','A11')}
    print(name(BASE),save(BASE/'verified.json',dict(registration=r,report=out)),flush=True)
if __name__=='__main__':run()
