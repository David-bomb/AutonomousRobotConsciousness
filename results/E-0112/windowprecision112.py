"""M-62. Fixed W45 positions only. Measure sensitivity to row placement on CPU.
Only replay the recorded training commands. No policy step, optimizer or dev evaluation.
"""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import windowtargets112 as m
from collections import Counter
import itertools
np=m.np;fit=m.fit;w=m.w;torch=m.torch
ENTRY=Path(__file__);BASE=X/'checks/target-precision'/digest(ENTRY)[:10]
PRIOR='3c91e822bb1f3a1ae31ddf6dd9d4c65a29a6aaeabe43e95ef0cbbaa5086e86e9'
K='W45';SIDES=('fixed','own')
def bind():
    old=json.loads(w.checked(m.BASE/'verified.json',PRIOR))
    draws=json.loads(w.checked(m.PREVIOUS,m.PREV))
    require(old['draws']==m.PREV and old['source']==digest(m.ENTRY)and
            digest(w.ENTRY)==draws['code']and w.preflight()==draws['registered']and
            fit.CASES==F/'family-frontier/train.json'and old['train']==m.CASES and pin.verify()==PRE,'prior control')
    return old['results'][K],draws['actors'][K]
def asbytes(x):
    return np.ascontiguousarray(x).tobytes()
def expected(net,obs,order):
    scores=[];keys=[]
    for i in range(0,len(order),32):
        feed=fit.batch([obs[j]for j in order[i:i+32]],'cpu')
        keys+=m.signatures(feed)
        scores.append(net(*feed))
    return torch.cat(scores),keys
def baseline(side,tasks,weights,point,prior,draws,fn):
    fit.setup(95002)
    doc,slots=w.inspect(K,side);record,_,_=w.material(K,side)
    require(doc==draws[side]and point['receipt']['weights']==doc['code']['actor'],'actor')
    net=fit.act.cpu_policy(weights)
    net.eval()
    rows=record['events'];obs=[];steps=0
    for v in rows:
        player=fit.course.CourseRide(tasks[v['id']])
        for command in v['prefix']:
            require(not player.step(int(command))[1],'bad training prefix')
            steps+=1
        obs.append(fit.observation(player.view()))
    q,sign=expected(net,obs,list(range(len(obs))))
    raw=[v['values']for v in rows];r=torch.tensor(raw,dtype=q.dtype)
    p=fn(q,r,8).cuda()
    old=prior['details'][side]
    require(old['commands']==steps and len(rows)==old['events']and
            fit.fingerprint(q)==doc['code']['scores']==old['scores']and
            fit.fingerprint(p)==doc['code']['target']==old['sha']and
            fit.net_digest(net)==doc['code']['actor'],'W45 base')
    positions={};draws_of=Counter()
    for i,key,_ in slots['first']:
        require(key==(rows[i]['id'],rows[i]['prefix'],0) and positions.setdefault(key,i)==i,'ambiguous input')
        draws_of[i]+=1
    require(sum(draws_of.values())==128*96,'training slots')
    return dict(pos=positions,frequencies=draws_of,net=net,q=q,r=r,p=p.cpu(),obs=obs,keys=sign,raw=raw,
                summary=dict(actor=doc['code']['actor'],scores=old['scores'],target=old['sha'],
                             steps=steps,rows=len(obs),inputs=sha(pack(sign)),unique=len(positions)))
def subset(case,keys):
    indices=[case['pos'][k] for k in keys]
    return dict(ix=indices,inputs=[case['keys'][i]for i in indices],raw=[case['raw'][i]for i in indices],
                counts=[case['frequencies'][i] for i in indices],**{k:case[k][indices]for k in ('q','r','p')})
def diff(a,b):
    require(a.shape==b.shape and a.ndim==2 and len(a)>0,'paired arrays')
    x=m.values(a);y=m.values(b)
    gap=np.max(np.abs(x.astype(np.float64)-y),axis=1)
    ab=x.argmax(1)!=y.argmax(1)
    byte=np.array([asbytes(u)!=asbytes(v)for u,v in zip(x,y,strict=True)])
    return dict(n=len(x),bytes=int(byte.sum()),numeric=int((gap>0).sum()),maximum=float(gap.max()),
                over_1e_minus_6=int((gap>1e-6).sum()),over_1e_minus_3=int((gap>1e-3).sum()),different_winner=int(ab.sum()))
def swaps(raw,side,a,b,fn):
    variants={};indices=side['ix']if side else None
    for q,r in itertools.product('ab',repeat=2):
        score=(a if q=='a'else b)['q']
        ret=(a if r=='a'else b)['r']
        if side:
            iq=raw['q'].clone();ir=raw['r'].clone()
            iq[indices]=score;ir[indices]=ret
            p=fn(iq,ir,8)[indices]
        else:p=fn(score,ret,8)
        m.values(p)
        variants[q+r]=p
    return variants
def evaluate(d):
    return {f'{a}-{b}':diff(d[a],d[b])for a,b in itertools.combinations(sorted(d),2)}
def row_layout(case,side):
    net=case['net'];obs=case['obs'];indices=side['ix'];original=side['q']
    variants={'native':original};hashes=side['inputs']
    common=list(range(len(indices)))
    for k,perm in [('common',common),('reverse',common[::-1]),('rotate',common[1:]+common[:1])]:
        v,sig=expected(net,obs,[indices[j]for j in perm]);inv=np.argsort(perm).tolist()
        require([sig[j]for j in inv]==hashes,'permutation inputs')
        variants[k]=v[inv]
    copies=[];num=0;worst=0.;switch=0;slots=Counter()
    for ix,key in zip(indices,hashes,strict=True):
        v,sig=expected(net,obs,[ix]*32)
        require(sig==[key]*32,'duplication inputs')
        z=m.values(v)
        num+=int(len({asbytes(row)for row in z})>1)
        switch+=int(len(set(z.argmax(1).tolist()))>1)
        worst=max(worst,float(np.max(np.ptp(z.astype(np.float64),axis=0))))
        copies.append(v)
        for j in range(32):
            if asbytes(z[j])!=asbytes(z[0]):slots[j]+=1
    cube=torch.stack(copies)
    variants['row0']=cube[:,0,:]
    variants['same_slot']=cube[common,[i%32 for i in indices],:]
    return variants,dict(pairs=evaluate(variants),slots=dict(slots),distinct_within_32=num,within_32_winner=switch,
                         worst_within_32=worst,sha={k:fit.fingerprint(v)for k,v in variants.items()})
def winners(x):
    a=m.values(x)
    sorted_=np.sort(a.astype('float64'),axis=1)
    gaps=sorted_[:,-1]-sorted_[:,-2]
    return dict(count=len(a),ties=int((gaps==0).sum()),gap_min=float(gaps.min()),
                gap_med=float(np.median(gaps)),gap_max=float(gaps.max()))
def detail(a,b,vet,ca,cb):
    rows=[];pair={}
    for j in range(len(a['inputs'])):
        x=a['ix'][j];y=b['ix'][j]
        qa,qb=[m.values(t['q'][j:j+1])[0]for t in (a,b)]
        ra,rb=[m.values(t['r'][j:j+1])[0]for t in (a,b)]
        flags=dict(json_value=a['raw'][j]!=b['raw'][j],json_bytes=pack(a['raw'][j])!=pack(b['raw'][j]),
                   return_value=bool((ra!=rb).any()),return_bytes=asbytes(ra)!=asbytes(rb),
                   scores_value=bool((qa!=qb).any()),scores_bytes=asbytes(qa)!=asbytes(qb))
        p={k:m.values(v[j:j+1])[0]for k,v in vet.items()}
        for k,q in p.items():flags[k+'_winner']=int(q.argmax())
        flags.update(changed=asbytes(p['aa'])!=asbytes(p['bb']),
                     flip=flags['aa_winner']!=flags['bb_winner'],
                     q_alone=asbytes(p['aa'])!=asbytes(p['ba']),
                     r_alone=asbytes(p['aa'])!=asbytes(p['ab']),
                     q_flip=flags['aa_winner']!=flags['ba_winner'],
                     r_flip=flags['aa_winner']!=flags['ab_winner'],
                     same_slot=x%32==y%32,tail_a=x>=len(ca['obs'])//32*32,tail_b=y>=len(cb['obs'])//32*32)
        flag='R'+str(int(flags['return_value']))+'Q'+str(int(flags['scores_value']))
        pair.setdefault(flag,[]).append(j)
        rows.append(dict(indices=[x,y],counts=[a['counts'][j],b['counts'][j]],view=a['inputs'][j],**flags))
    def report(where):
        tally={k:sum(rows[i][k]for i in where)for k,v in rows[0].items()if type(v)is bool}
        summary={k:v[where]for k,v in vet.items()}
        return dict(n=len(where),flags=tally,score=diff(a['q'][where],b['q'][where]),returns=diff(a['r'][where],b['r'][where]),
                    changes=evaluate(summary),top={k:winners(v)for k,v in summary.items()})
    pair['all']=list(range(len(rows)))
    filters={'same_raw':lambda t:not t['json_value'],'raw_different':lambda t:t['json_value'],
             'flip':lambda t:t['flip'],'changed_with_same_raw':lambda t:t['changed']and not t['json_value'],
             'tail':lambda t:t['tail_a']or t['tail_b'],'full_both':lambda t:not(t['tail_a']or t['tail_b']),
             'same_slot':lambda t:t['same_slot'],'other_slot':lambda t:not t['same_slot']}
    for k,f in filters.items():pair[k]=[j for j,t in enumerate(rows)if f(t)]
    return dict(rows=rows,counts={k:len(v)for k,v in pair.items()},groups={k:report(ix)for k,ix in pair.items()if ix})
@torch.no_grad()
def run():
    require(not BASE.exists(),'already measured')
    prior,draws=bind()
    fit.setup(95002)
    require(torch.get_num_threads()==1,'CPU threads')
    tasks=fit.native_input(json.loads(w.checked(fit.CASES,m.CASES))['native'])
    weights,pt=m.original(K)
    require(prior['teacher']==pt,'parent')
    fn=fit.prep_api().margin.target
    ca,cb=[baseline(k,tasks,weights,pt,prior,draws,fn)for k in SIDES]
    keys=sorted(ca['pos'].keys()&cb['pos'].keys())
    a,b=subset(ca,keys),subset(cb,keys)
    require(a['inputs']==b['inputs']and len(keys)==852,'unaligned inputs')
    direct=diff(a['p'],b['p'])
    old=prior['common']['first']
    require(direct['bytes']==old['disjoint_bytes']and direct['different_winner']==old['always_different_argmax']and
            direct['maximum']==old['max_absolute'],'different baseline')
    left,right,compact=swaps(ca,a,a,b,fn),swaps(cb,b,a,b,fn),swaps(None,None,a,b,fn)
    require(diff(left['aa'],a['p'])['bytes']==diff(right['bb'],b['p'])['bytes']==0,'restored margins')
    layout={k:dict(first_second=diff(left[k],right[k]),first_compact=diff(left[k],compact[k]),
                     second_compact=diff(right[k],compact[k]))for k in compact}
    mixed=dict(aa=a['p'],bb=b['p'],ab=left['ab'],ba=left['ba'])
    actual=detail(a,b,mixed,ca,cb)
    x,lx=row_layout(ca,a);y,ly=row_layout(cb,b)
    equal_input={k:diff(x[k],y[k])for k in x}
    # Identical feature rows in canonical order, compare fixed and own returns separately.
    aligned={k:fn(scores,batch['r'],8)for k,scores,batch in (('aa',x['common'],a),('ab',x['common'],b),
             ('ba',y['common'],a),('bb',y['common'],b))}
    strided={}
    for kind in ('q','r'):
        v=a[kind];buf=torch.empty((len(v),16),dtype=v.dtype)
        view=buf[:,::2];view.copy_(v)
        require(not view.is_contiguous() and torch.equal(view,v),'stride')
        p=fn(view,a['r'],8)if kind=='q'else fn(a['q'],view,8)
        strided[kind]=diff(compact['aa'],p)
    for k,r in zip(SIDES,(ca,cb),strict=True):
        require(fit.net_digest(r['net'])==draws[k]['code']['actor'],'actor drift')
    require((prior,draws)==bind()and m.original(K)[1]==pt and pin.verify()==PRE,'changed sources')
    return dict(prior=PRIOR,teacher=pt,source=digest(ENTRY),baseline={s:t['summary']for s,t in zip(SIDES,(ca,cb),strict=True)},
                common=sha(pack(keys)),native=direct,observed=actual,layout=layout,full_fixed=evaluate(left),full_own=evaluate(right),
                compact=evaluate(compact),strides=strided,aligned=evaluate(aligned),
                within=dict(fixed=lx,own=ly),equal_input=equal_input,canonical=dict(fixed=diff(a['p'],aligned['aa']),own=diff(b['p'],aligned['bb'])),
                scope='CPU float32 and exact archived training events, first tied index. No inference about untested kernels, optimizer states, or terminal outcomes.')
if __name__=='__main__':
    result=run()
    require(not BASE.exists(),'prior result')
    BASE.mkdir(parents=True,exist_ok=False)
    raw=pack(result)
    with (BASE/'verified.json').open('xb')as handle:
        require(handle.write(raw)==len(raw),'short output')
        handle.flush();os.fsync(handle.fileno())
    require(digest(BASE/'verified.json')==sha(raw),'output')
    print(name(BASE),sha(raw),result['native'],flush=True)
