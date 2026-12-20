"""Numerics and time gate before using captured W and A backward graphs.
Only Batch and Fitting, unchanged PCG, Adam and CE, nonstochastic fixed minibatch.
"""
import contextlib,time,sys,weakref
from pathlib import Path
from unittest.mock import patch
import offline112 as fit,safeexec112 as checked,protectfit112 as safety
from scope112 import X,require,read,digest,save,name,sha,pack
torch=fit.torch
np=fit.np
BASE=X/'checks/dense-gate'/digest(Path(__file__))[:10]
class Captured:
    def __init__(self,l):
        self.params=tuple(l.net.parameters())
        self.model=weakref.ref(l.net)
        self.graph=None
        require(len(self.params)==10 and all(p.requires_grad and not p.grad_fn for p in self.params),'fully trainable')
    def compute(self,args):
        q=self.model()(*args[:3])
        val=fit.OFF['objective'](q,*args[3:])
        gs=torch.autograd.grad(val,self.params)
        return val.detach(),gs
    def tensors(self,data,idx):
        if data.extra is None:a=data.native.extract(idx)
        else:
            require((idx[:48]<data.n).all()and(idx[48:]>=data.n).all(),'batch order')
            x=data.native.extract(idx[:48]);y=data.extra.extract(idx[48:]-data.n)
            a={k:np.concatenate((x[k],y[k]))for k in x}
        return tuple(torch.as_tensor(a[k],dtype=dt,device='cpu')for k,dt in zip(('grids','geometry','local','action','reward'),(torch.uint8,torch.long,torch.float32,torch.long,torch.float32),strict=True))
    def run(self,l,data,idx):
        require(len(idx)==96 and self.model()is l.net,'method')
        args=self.tensors(data,idx)
        if self.graph is None:
            self.buf=tuple(v.to('cuda',non_blocking=True)for v in args)
            self.side=torch.cuda.Stream();self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                for _ in range(3):answer=self.compute(self.buf)
            torch.cuda.current_stream().wait_stream(self.side)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=self.side):self.result=self.compute(self.buf)
            self.graph.replay()
            require(fit.fingerprint(self.result)==fit.fingerprint(answer),'capture mismatch')
        else:
            for a,b in zip(self.buf,args,strict=True):a.copy_(b,non_blocking=True)
            self.graph.replay()
        val,grads=self.result
        for p,g in zip(self.params,grads,strict=True):p.grad=g
        return val
TABLE=weakref.WeakKeyDictionary()
def step(l,data):
    if type(data)is not fit.Batch or type(l)is not fit.Fitting:return ORIGINAL(l,data)
    if l not in TABLE:TABLE[l]=Captured(l)
    idx=data.pick(l.rng)
    l.optim.zero_grad(set_to_none=True)
    loss=TABLE[l].run(l,data,idx)
    norm=torch.nn.utils.clip_grad_norm_(l.net.parameters(),1.,error_if_nonfinite=True)
    l.optim.step()
    val,grad=float(loss),float(norm)
    l.nonzero+=int(grad!=0);l.step+=1;l.total+=val;l.draws+=len(idx)
    return dict(step=l.step,indices=idx.tolist(),loss=val,norm=grad)
ORIGINAL=fit.Fitting.step_once
def test():
    fit.setup()
    state,receipt,native,cls,_=safety.source('W')
    both=fit.Batch(native.native,fit.history_bank('goal'))
    reg=fit.pin(BASE,dict(device=fit.profile(torch),control=receipt,method='W-native and A-mixed from W128; warm caches before ABBA; graph setup included; no transfer',native=native.items,combined=both.items,
                          repeats=['ordinary','graph','graph','ordinary'],steps=64,bound=0.95),
                 [Path(__file__),Path(fit.__file__),*checked.inputs(),checked.proof(checked.TEST),fit.OLD/'verified.json'])
    report={};times=[0.,0.];passed=True
    with checked.install():
        for label,data in (('native',native),('mixed',both)):
            ordered=[]
            ref=None;dur=[0.,0.]
            for ordinal,(n,graph) in enumerate([(6,False),(6,True),(64,False),(64,True),(64,True),(64,False)]):
                l=cls(None);l.restore(state)
                g={};hooks=fit.first_updates(l,g)
                ls=[]
                torch.cuda.synchronize();start=time.perf_counter()
                for j in range(n):
                    ls.append((step if graph else ORIGINAL)(l,data))
                    if j==0:
                        for hook in hooks:hook.remove()
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                outcome=dict(log=sha(pack(ls)),probe=g,state=fit.fingerprint(l.state()))
                del l
                if ordinal==0 or ordinal==2:ref=outcome
                require(ref==outcome,label+' mismatch '+str(ordinal))
                ordered.append(dict(elapsed=elapsed,captured=graph,steps=n,**outcome))
                if n==64:dur[int(graph)]+=elapsed
                print(label,n,graph,round(elapsed,4),outcome['state'][:12],flush=True)
            passed=passed and dur[1]<dur[0]
            times=[x+y for x,y in zip(times,dur,strict=True)]
            report[label]=ordered
    ratio=times[1]/times[0]
    approved=bool(passed and ratio<=.95)
    proof=dict(registration=reg,trials=report,times=times,ratio=ratio,approved=approved)
    save(BASE/'verified.json',proof)
    print(name(BASE),times,ratio,approved,flush=True)
if __name__=='__main__':test()
