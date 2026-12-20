"""H-40. Bind Adam positions to the actual recipient in full-parameter groups.
For selected late masks, probe only the linear action of the installed gradient hooks.
"""
from scope112 import *
import cutlist112
import restorelinks112 as fix
import contextlib
from unittest.mock import patch
ENTRY=Path(__file__)
torch=fix.learn.torch
CHECK=fix.preflight
def binding(optim,params):
    params=list(params)
    require(isinstance(optim,torch.optim.Adam)and len(optim.param_groups)==1 and params,'parameter groups')
    live=optim.param_groups[0]['params']
    require(len(live)==len(params)==len({id(p)for p in params})and
            all(a is b for a,b in zip(live,params,strict=True)),'foreign or reordered parameters')
def mask(net,cols,units=None):
    """No forward, loss, optimizer call, accumulation, RNG or modification of .grad."""
    if cols is None:
        require(all(p.requires_grad for p in net.parameters()),'disabled parameter')
        return dict(kind='all',count=sum(p.numel()for p in net.parameters()))
    selected=['head.0.weight','head.0.bias','head.2.weight'] if cols=='units' else ['head.0.weight']
    enabled={k:v for k,v in net.named_parameters()if v.requires_grad}
    require(list(enabled)==selected,'wrong trainable parameters')
    if cols=='units':require(len(units)==len(set(units))==16,'units')
    else:require(type(cols)is list and len(cols)==len(set(cols))>0,'columns')
    before=[p.grad for p in net.parameters()]
    with torch.enable_grad():
        tensors=tuple(enabled.values())
        # Feed a distinct, nonzero cotangent directly at every trainable leaf.
        tests=tuple(torch.arange(1,p.numel()+1,dtype=p.dtype,device=p.device).reshape_as(p)for p in tensors)
        result=torch.autograd.grad(tuple(v*1 for v in tensors),tensors,grad_outputs=tests)
    stats={}
    for k,g,u in zip(enabled,result,tests,strict=True):
        want=torch.zeros_like(u)
        if cols=='units':
            if k=='head.2.weight':want[:,units]=u[:,units]
            else:want[units]=u[units]
        else:want[:,cols]=u[:,cols]
        require(torch.equal(g,want),'gradient binding '+k)
        stats[k]=int(torch.count_nonzero(g))
    require(all(p.grad is prev for p,prev in zip(net.parameters(),before,strict=True)),'gradient accumulation')
    return dict(kind='units'if cols=='units'else'columns',counts=stats,allowed=units if cols=='units'else cols)
@contextlib.contextmanager
def install():
    require(fix.preflight is CHECK,'prior binding')
    def guarded(l,q,st):
        binding(l.optim,l.net.parameters())
        CHECK(l,q,st)
    with patch.object(fix,'preflight',guarded):yield
