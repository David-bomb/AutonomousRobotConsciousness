"""M-53. Reconstruct only frozen W44/W45 targets at the signed training positions.
No rollout, parameter update, use of a held-out map or decision by a moving agent.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import windowdraws112 as w,latefit112 as fit,bridge112 as bridge
from collections import Counter,defaultdict
import numpy as np
ENTRY=Path(__file__);BASE=X/'checks/offline-targets'/digest(ENTRY)[:10]
torch=fit.torch
CASES='de3662ad388af196c493e6ebf2e8d51c5e0527d5ee32081e6e5ae178ef6b73e5'
PARENT={'W44':('R43',4096),'W45':('R44',1024)}
PREVIOUS=X/'checks/offline-selection/4ce24f6a59/verified.json'
PREV='f9dfaa3d1affab958b0cb4fb247909351ccdf1ba36c3623e1615fa8d2f21be42'
def original(k):
    src='checks/late-totals/2414dfb569/own.json'
    tag,limit=PARENT[k]
    pt=json.loads(w.checked(X/src,w.SIGNED[src]))['stages'][tag]['points'][-1]
    contract=D/pt['locus']
    require(contract==X/'late'/tag/'A'/f'{tag}-{limit}'/'contract.json','source')
    cfg=json.loads(w.checked(contract,pt['sha']))
    meta,state,_,_=bridge.obtain(contract.parent,cfg)
    require(bridge.receipt(meta)==pt['receipt'] and fit.initial_weights(state['net'])==meta['weights'],'teacher')
    return state['net'],pt
def signatures(inputs):
    arrays=[v.detach().cpu().contiguous().numpy()for v in inputs]
    require(len(arrays)==3 and len(set(map(len,arrays)))==1,'input batch')
    return [sha(b''.join(a.tobytes()for a in row))for row in zip(*arrays,strict=True)]
def values(q):
    require(bool(torch.isfinite(q).all()) and q.shape[1]==8 and q.dtype==torch.float32,'scores')
    return q.detach().cpu().contiguous().numpy()
def hold(store,key,x,prob):
    if key not in store:store[key]=[x,set()]
    require(store[key][0]==x,'same position different inputs')
    store[key][1].add(prob.tobytes())
def targets44(meta,folder,weights,ids,keys,registered):
    # Same model state, exact original order and batch size of the teacher.
    bank=fit.LateBank('W44',weights,(meta,folder))
    require(bank.items==registered and not bank.teacher.training,'teacher configuration')
    stored={'visible':{},'first':{}};ledgers=defaultdict(list)
    for step,batch_ids in enumerate(ids):
        indexes=np.asarray(batch_ids,dtype=np.int64)
        x=bank.api.inputs(bank.raw,indexes[:80],'cuda')
        q=bank.teacher(*x)
        prob=values((q/.25).softmax(1))
        hard=np.eye(8,dtype='<f4')[bank.raw['action'][indexes[80:]]]
        for kind,beg,count,inputs,p in [('visible',0,80,x,prob),('first',80,16,bank.api.inputs(bank.raw,indexes[80:],'cuda'),hard)]:
            sigs=signatures(inputs)
            ledgers[kind].append(sha(p.tobytes()))
            for j in range(count):
                i,identity,label=keys[kind][step*count+j]
                require(i==batch_ids[j+beg] and (kind!='first' or label[0]==int(p[j].argmax())),'slot')
                hold(stored[kind],identity,sigs[j],p[j])
    require(fit.net_digest(bank.teacher)==registered['actor'],'changed teacher')
    return stored,dict(streams={t:sha(pack(data))for t,data in ledgers.items()},batches=128,
                     proof='Teacher batch reconstruction. There is no signed full softmax for W44.')
def targets45(meta,tasks,weights,ids,keys,registered):
    rows=meta['events']
    teacher=fit.act.cpu_policy(weights)
    observations=[];pre=0;returns=[]
    for rec in rows:
        ride=fit.course.CourseRide(tasks[rec['id']])
        for command in rec['prefix']:
            require(not ride.step(int(command))[1],'invalid training prefix')
            pre+=1
        observations.append(fit.observation(ride.view()))
        returns.append(rec['values'])
    logits=[];inputs=[]
    for start in range(0,len(rows),32):
        batch=fit.batch(observations[start:start+32],'cpu')
        logits.append(teacher(*batch))
        inputs.extend(signatures(batch))
    q=torch.cat(logits)
    target=fit.prep_api().margin.target(q,torch.tensor(returns,dtype=q.dtype),8).cuda()
    require(fit.fingerprint(q)==registered['scores']and fit.fingerprint(target)==registered['target'] and
            fit.net_digest(teacher)==registered['actor'],'saved teachers or targets differ')
    prob=values(target);actions=values(q).argmax(1)
    mis=[int(a!=r['action'])for a,r in zip(actions,rows,strict=True)]
    first={i for i,r in enumerate(rows)if 'first'in r['labels']}
    require(sum(mis)==registered['mismatch']and sum(mis[i]for i in first)==registered['mismatch_first'],'mismatch')
    out={};distribution=Counter();tot=0
    for slot,(idx,key,_)in enumerate(keys['first']):
        require(idx==ids[slot//96][slot%96]and idx in first,'position')
        hold(out,key,inputs[idx],prob[idx])
        tot+=mis[idx]
        command=rows[idx]['action'];rank=int(np.sum(prob[idx]>prob[idx,command]))+1
        distribution[rank]+=1
    return dict(first=out),dict(sha=registered['target'],scores=registered['scores'],commands=pre,events=len(rows),
             batches=len(logits),last=len(logits[-1]),argmax_disagreements=tot,ranks_of_recorded_action=dict(distribution))
def compare(a,b):
    common=sorted(a.keys()&b.keys())
    data=Counter();maxdiff=0.;maxtv=0.
    for key in common:
        x,left=a[key];y,right=b[key]
        require(x==y,'common prefix changed input bytes')
        data['same_bytes_set']+=left==right
        data['disjoint_bytes']+=not bool(left&right)
        pairs=[(np.frombuffer(u,dtype='<f4'),np.frombuffer(v,dtype='<f4'))for u in left for v in right]
        gap=[np.abs(u.astype('float64')-v.astype('float64'))for u,v in pairs]
        maxdiff=max(maxdiff,max(float(np.max(g))for g in gap))
        maxtv=max(maxtv,max(float(np.sum(g))*.5 for g in gap))
        data['all_float_different']+=all(bool(np.any(g))for g in gap)
        data['always_above_1e-6']+=all(float(np.max(g))>1.e-6 for g in gap)
        data['always_above_1e-3']+=all(float(np.max(g))>1.e-3 for g in gap)
        data['always_different_argmax']+=all(u.argmax()!=v.argmax()for u,v in pairs)
        data['some_different_argmax']+=any(u.argmax()!=v.argmax()for u,v in pairs)
    return dict(positions=len(common),repeated_distinct_bytes=[sum(len(rec[1])>1 for rec in m.values())for m in (a,b)],
                max_absolute=maxdiff,max_total_variation=maxtv,**dict(data))
@torch.no_grad()
def run():
    require(not BASE.exists()and fit.CASES==F/'family-frontier/train.json','scope')
    selection=json.loads(w.checked(PREVIOUS,PREV))
    require(digest(w.ENTRY)==selection['code']and w.preflight()==selection['registered'],'draw setup')
    fit.setup(95002)
    tasks=fit.native_input(json.loads(w.checked(fit.CASES,CASES))['native'])
    result={}
    for k in PARENT:
        weights,pt=original(k)
        both=[];detail={}
        for side in ('fixed','own'):
            fit.setup(95002)
            verified,slots=w.inspect(k,side)
            require(verified==selection['actors'][k][side],'other selection')
            meta,folder,_=w.material(k,side)
            registered,ids,_=w.tape(k,side)
            require(registered['actor']==pt['receipt']['weights'],'actor')
            if k=='W44':got,note=targets44(meta,folder,weights,ids,slots,registered)
            else:got,note=targets45(meta,tasks,weights,ids,slots,registered)
            both.append(got);detail[side]=note
        effect={kind:compare(both[0][kind],both[1][kind])for kind in both[0]}
        for key,z in effect.items():require(z['positions']==selection['actors'][k]['comparison'][key]['shared']['positions'],'positions')
        result[k]=dict(teacher=pt,details=detail,common=effect)
    require(result['W44']['common']['first']['all_float_different']==35 and pin.verify()==PRE,'hard targets or imports')
    return dict(source=digest(ENTRY),draws=PREV,train=CASES,results=result,
        limits='Frozen training inputs. Counts are by unique position. Argmax uses the first tied index. No update, causal parameter claim or off-panel inference.')
if __name__=='__main__':
    proof=run()
    print(name(BASE),save(BASE/'verified.json',proof))
