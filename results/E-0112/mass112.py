"""M-39. First divergent command, once per saved prefix. No fitting and no simulator calls."""
from scope112 import *
import cutlist112
import numpy as np
import torch

HERE=Path(__file__)
OUT=X/'checks/prefix-mass'/digest(HERE)[:10]
def independent(q,a,start,won,mask,raw,rewards,temp,rescue):
    """Use probability flow and backward induction per task. The supplied table is never used to define the expected labels."""
    n=len(q)
    require(q.shape==raw.shape==mask.shape==rewards.shape==(n,8) and a.shape==won.shape==(n,), 'observation arrays')
    require(temp>0 and np.isfinite(q).all() and (0<=a).all() and (a<8).all() and mask.dtype==won.dtype==bool,'inputs')
    begin=np.flatnonzero(start);end=np.r_[begin[1:],n]-1
    require(len(begin)==960 and begin[0]==0 and (begin<=end).all(),'960 task boundaries')
    rows=np.arange(n);g=(rows,a)
    require(np.array_equal(won,np.repeat(won[end],end-begin+1)),'mixed outcomes')
    require(not mask[g].any() and not raw[~mask].any(),'unmeasured as measured')
    for v in (raw,rewards):
        require((np.isfinite(v)&((v==0)|((v>=.85)&(v<=1)))).all(),'reward range')
    greedy=rewards[end,a[end]]
    require(np.array_equal(greedy>0,won[end]),'last label')
    checked=raw.copy()
    if rescue:checked[won]=0
    checked[end,a[end]]=greedy
    require(np.array_equal(checked,rewards),'target mismatch or duplicate greedy')
    q=q.astype('f8')
    unscaled=(q-q.max(1,keepdims=True))/float(temp)
    prob=np.exp(unscaled);prob/=prob.sum(1,keepdims=True)
    p=prob[g]
    prefix=np.empty(n,dtype='f8')
    backwards=rewards.astype('f8')
    value=np.empty(n,dtype='f8')
    for l,r in zip(begin,end,strict=True):
        prefix[l]=1
        prefix[l+1:r+1]=np.cumprod(p[l:r])
        for i in range(r,l-1,-1):
            if i<r:backwards[i,a[i]]=value[i+1]
            value[i]=prob[i]@backwards[i]
    grad=prefix[:,None]*prob*(backwards-value[:,None])/(960*temp)
    first=prefix[:,None]*prob
    first[g]=0.
    terminal=prefix[end]*p[end]
    digests={}
    def group(x):return np.add.reduceat(x.sum(1,dtype='f8'),begin)
    missed=group(first*(~mask))
    positive=group(first*(raw>0))
    zero=group(first*(mask&(raw==0)))
    total=missed+positive+zero+terminal
    mass_error=np.abs(total-1)
    require(mass_error.max()<2e-12,'probability not conserved')
    term=greedy*terminal
    reached=group(first*raw)
    observed=term+reached
    withheld=group(first*np.where((raw>0)&(rewards==0),raw,0.))
    restored=value[begin]+withheld
    require(np.max(np.abs(restored-observed))<2e-12 and (observed+missed<=1+2e-12).all(),'return bounds')
    win=won[end]
    require(not withheld[~win].any() and (rescue or not withheld.any()),'rescue filter')
    by={'term_win':terminal*win,'term_loss':terminal*(~win),'positive_rescue':positive*(~win),'positive_retained':positive*win,
        'measured_failure':zero,'unmeasured_on_win':missed*win,'unmeasured_on_loss':missed*(~win),
        'reward_greedy':term,'reward_other':reached,'filtered_reward':withheld,'optimized':value[begin],
        'known_reward':observed,'max_if_all_unknown_win':observed+missed}
    stats={k:float(v.mean())for k,v in by.items()}
    stats.update(max_mass_error=float(mass_error.max()),max_missing=float(missed.max()),missing_over_001=int((missed>.01).sum()),
            missing_over_010=int((missed>.10).sum()),first_unknown_mass=float((first[begin]*(~mask[begin])).sum()/960),
            first_positive_mass=float((first[begin]*(raw[begin]>0)).sum()/960),nonzero_gradient_rows=int((grad!=0).any(1).sum()),
            max_logit_gradient=float(np.abs(grad).max()),gradient_sha256=sha(grad.astype('<f8').tobytes()))
    return stats,grad,by

def compare(score,x,a,base,r,temp,ref,g):
    result={}
    for dt in (torch.float32,torch.float64):
        z=x.detach().to(dt).clone().requires_grad_()
        v=score(z,a,base,r.to(dt),temp=temp)
        diff,=torch.autograd.grad(v,z)
        change=diff.detach().cpu().double().numpy()-g
        value=v.item();delta=abs(ref-value)
        largest=np.unravel_index(np.abs(change).argmax(),change.shape)
        errors=dict(value=value,difference=delta,gradient_max=float(np.abs(change).max()),position=list(map(int,largest)),
            gradient_l1=float(np.abs(change).sum()),reference_l1=float(np.abs(g).sum()),grad_file=sha(diff.detach().cpu().contiguous().numpy().tobytes()))
        result[str(dt).split('.')[-1]]=errors
        limit,maximum=(3e-5,5e-6)if dt==torch.float32 else(3e-10,5e-10)
        require(delta<=limit and errors['gradient_max']<=maximum,'backward '+str(errors))
    return result

def fixture():
    n=1920
    q=np.zeros((n,8),dtype='f4');a=np.zeros(n,dtype='i8');start=np.arange(n)%2==0
    mask=np.zeros_like(q,dtype=bool);mask[start,1]=True
    raw=q.copy();raw[start,1]=.875
    out=[]
    for success,rescue in ((True,False),(True,True),(False,True)):
        won=np.full(n,success,dtype=bool);r=raw.copy()
        if rescue:r[won]=0.
        if success:r[~start,0]=1.
        args=(q,a,start,won,mask,raw,r,.025,rescue)
        stats,grad,c=independent(*args)
        require(stats['optimized']==(int(success)+7*int(not(success and rescue)))/64 and
                np.all(c['max_if_all_unknown_win']-c['known_reward']==55/64),'two-action hand computation')
        # Match the very first derivative with a centred perturbation on a single task.
        y=[]
        for sign in (-1,1):
            z=q.astype('f8');z[0,1]=sign*1e-6
            y.append(independent(z,*args[1:])[0]['optimized'])
        require(abs((y[1]-y[0])/2e-6-grad[0,1])<2e-9,'independent derivative')
        out.append(stats['optimized'])
    rejected=[]
    for label in ('nonterminal_greedy','missing_measure','active_greedy','task','bad_win','missing_value','mixed_win'):
        z,u,b,w,m,h,r=[t.copy()for t in args[:7]]
        if label=='nonterminal_greedy':r[0,0]=1
        elif label=='missing_measure':m[0,1]=False
        elif label=='active_greedy':m[1,0]=True
        elif label=='task':b[0]=False
        elif label=='bad_win':r[1,0]=1
        elif label=='missing_value':r[0,1]=0
        else:w[0]=True
        try:independent(z,u,b,w,m,h,r,.025,True)
        except ValueError:rejected.append(label)
        else:raise ValueError('accepted '+label)
    return dict(code=digest(HERE),scores=out,rejected=rejected,per_case_missing=55/64)
if __name__=='__main__':
    v=fixture()
    print(name(OUT),save(OUT/'checks.json',v),v)
