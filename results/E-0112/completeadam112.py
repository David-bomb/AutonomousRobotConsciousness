"""M-52. Additional precondition for complete early transfers only. Weight-only transfers stay unchanged."""
from scope112 import *
import cutlist112
import contextlib
from unittest.mock import patch
import seedload112 as base
s=base.src
ENTRY=Path(__file__)
PREVIOUS=base.checked
def full(l,st):
    groups=st['adam']['param_groups'];saved=st['adam']['state']
    n=st['counters']['updates'];live=list(l.net.named_parameters())
    ids=list(range(len(live)))
    require(type(n)is int and n>0 and len(live)==10 and len(groups)==len(l.optim.param_groups)==1,'complete early count')
    require(groups[0]['params']==ids and all(type(i)is int for i in groups[0]['params']) and
            set(saved)==set(ids)and all(type(i)is int for i in saved),'early Adam coverage or order')
    params=l.optim.param_groups[0]['params']
    require(len(params)==len(live) and all(t is p for (_,t),p in zip(live,params,strict=True)),'parameter binding')
    for i,(k,p) in enumerate(live):
        t=saved[i]
        require(set(t)=={'step','exp_avg','exp_avg_sq'},'moment fields')
        step=t['step']
        require(s.torch.is_tensor(step) and step.dtype==s.torch.float32 and step.ndim==0 and
                step.item()==n,'wrong early clock')
        for field in ('exp_avg','exp_avg_sq'):
            value=t[field]
            require(s.torch.is_tensor(value) and value.dtype==p.dtype and value.shape==p.shape and
                    value.layout==p.layout and bool(s.torch.isfinite(value).all()),'moment for '+k)
        require(not bool((t['exp_avg_sq']<0).any()),'negative second moment')
def checked(l,st,weights_only=False):
    if not weights_only:full(l,st)
    return PREVIOUS(l,st,weights_only)
@contextlib.contextmanager
def install():
    require(base.checked is PREVIOUS and s.apply is base.APPLY,'load order')
    with patch.object(base,'checked',checked):yield
