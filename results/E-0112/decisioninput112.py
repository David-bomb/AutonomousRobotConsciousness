"""M-32. Direct loss-input checks only, no policy construction or weight updates."""
from scope112 import *
import cutlist112
import anchorcopy112 as source,gradchoice112 as recorded
from engine112 import setup,torch,profile,pin
from reissue112 import paired_read
import collections,math,zlib,struct
FILE=Path(__file__);HOME=X/'checks/choice-attribution'/digest(FILE)[:10]
def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def probe(loss,g,action,scale,n,p):
    require(n in [3,4] and p in range(n),'test shape')
    row=g['rides'];act=torch.zeros(n,32,dtype=torch.long,device='cuda')
    reward=torch.zeros(n,32,dtype=torch.float32,device='cuda')
    old=torch.zeros(n,8,dtype=torch.float32,device='cuda')
    old[p,action]=row[0]['decision']['logp'];act[p]=action
    reward[p]=reward.new_tensor([v['actual_return']for v in row])
    candidate=old.clone();candidate[p,action]+=math.log(scale)
    candidate.requires_grad_(True)
    result,clip=loss(candidate,old,act,reward,False);grad,=torch.autograd.grad(result,candidate)
    analytic=-math.fsum(r['decision']['weight']*r['decision']['advantage']*scale for r in row
                   if (scale<=1.2 and r['decision']['advantage']>=0)or(scale>=.8 and r['decision']['advantage']<0))/n
    value=float(grad[p,action]);require(abs(value-analytic)<2e-6,'chain rule')
    return dict(n=n,slot=p,ratio=scale,clip=float(clip),loss=float(result.detach()),derivative=value,expected=analytic)
def inspect(k):
    root=X/'roads/decision'
    tag=k+'-524288';proof,m,b=paired_read(root,tag)
    signed=read(source.BASE/'manifest.json')['experiments'][k][-1]
    require(proof==signed['proof'] and m['identity']['budget']==signed['budget'],'origin')
    original=read(recorded.POINT/(tag+'.json'))
    require(original['key']==proof['key'],'evidence')
    f=recorded.load_loss();totals=collections.Counter();details=[];tail=[];cases=[]
    for g in map(json.loads,b.splitlines()):
        items=[r['decision']for r in g['rides']]
        actions={t['action']for t in items};adv=[t['advantage']for t in items]
        require(g['accepted'] and len(adv)==32 and all(v['at']==items[0]['at']for v in items),'choice')
        gap=any(f32(x)!=f32(y) for x,y in zip(adv,g['adv'],strict=True))
        totals.update(groups=1,distinct_vectors=int(gap),different_raw=int(adv!=g['adv']),nonzero=int(any(adv)),
              one_action=int(len(actions)==1),active_one=int(len(actions)==1 and any(adv)),
              active_multi=int(len(actions)>1 and any(adv)))
        tail.append((g['group'],any(adv),len(actions),g['wins']))
        if len(actions)==1 and any(adv):
            a=items[0]['action']
            require(not k.endswith('eight') and len({t['logp']for t in items})==1 and
                    all(t['weight']==1/32 for t in items),'one actual outcome arm')
            measurements=[probe(f,g,a,s,n,i)for s in (1.,.75)for n in (3,4)for i in range(n)]
            at_old=max(abs(e['derivative']) for e in measurements if e['ratio']==1.)
            clipped=min(abs(e['derivative']) for e in measurements if e['ratio']<1.)
            require(at_old<1e-6 and clipped>1e-5,'expected cancellation and clipping')
            details.append(dict(i=g['group'],action=a,task=g['task'],max_old=at_old,min_clipped=clipped,
                mean=math.fsum(adv)/len(adv),measurements=measurements))
        if g['applied']:
            hot=any(g['norms']);active=any(d[1]for d in tail)
            totals.update(closures=1,hot=hot,hot_with_zero_tip=hot and not tail[-1][1],active_without_gradient=active and not hot)
            if active and not hot:cases.append(dict(groups=tail,norms=g['norms']))
            tail=[]
    require(not tail and totals['nonzero']==original['totals']['weighted_nonzero']and
        totals['different_raw']==original['different_diagnostics'],'totals')
    return dict(proof=proof,totals=totals,one_action=details,cases=cases)
def main():
    source.check('check')
    setup();reg=recorded.ROOT/'registration.json';orig=read(reg)
    methods=orig['spec']['order']
    prior=recorded.PUB/'524288-/verified.json'
    r=pin(HOME,dict(device=profile(torch),programs=methods,group=32,unit='direct derivative wrt one chosen log probability',
        conditions='All active one-action groups. Hold picked probabilities at source or multiply by 0.75. Other rows zero. Compare every position of the final 3- or 4-group minibatches.',
        limits='Stress ratio is a synthetic probe. Not the historical parameter gradients of a full network. No policy run.'),
        [FILE,source.HERE,source.BASE/'manifest.json',Path(recorded.__file__),F/'decision_course.py',reg,prior,*[recorded.POINT/(s+'-524288.json')for s in methods]])
    records={s:inspect(s)for s in methods}
    for s,record in records.items():
        ref=read(prior)['data'][s+'-524288']
        require(ref['counts']['nonidentical']==record['totals']['distinct_vectors'],'dtype control')
        print(s,dict(record['totals']),record['cases'])
    save(HOME/'verified.json',dict(registration=r,branches=records))
    print(name(HOME))
if __name__=='__main__':main()
