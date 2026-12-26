"""H-40. Verify mask behavior on the current learner before loading any trainable state.
Intended for W44/W45/T46 and unrestricted or column-limited GRPO, including aligned late controls.
"""
from scope112 import *
import cutlist112
import contextlib,copy
from unittest.mock import patch
import linkedparams112 as link,fitguard112 as fg,latebase112 as base
ENTRY=Path(__file__)
s=link.fix.learn;torch=s.torch
def probe(net,cols,units=None):
    rng=s.globals_rng();point=s.net_digest(net)
    original=[(p,p.grad,None if p.grad is None else p.grad.detach().clone())for p in net.parameters()]
    try:
        if cols is None:
            params=tuple(net.parameters())
            require(all(p.requires_grad for p in params),'disabled parameter')
            with torch.enable_grad():
                tests=tuple(torch.arange(1,p.numel()+1,dtype=p.dtype,device=p.device).reshape_as(p)for p in params)
                outputs=torch.autograd.grad(tuple(v*1 for v in params),params,grad_outputs=tests)
            require(all(torch.equal(t,x)for t,x in zip(tests,outputs,strict=True)),'unexpected mask')
            return dict(kind='full',count=sum(p.numel()for p in params))
        return link.mask(net,cols,units)
    finally:
        s.apply_rng(rng)
        with torch.no_grad():
            for p,prev,ref in original:
                if p.grad is not prev:p.grad=prev
                if prev is not None and not torch.equal(prev,ref):prev.copy_(ref)
        require(s.net_digest(net)==point,'hook changed model')
def declaration(meta):
    if 'allowed'in meta:
        return meta['allowed'],meta['units']
    return meta['options']['parameter_mask'],meta['options']['units']
@contextlib.contextmanager
def install(records=None,offline=True):
    """Use inside the authenticated reader contexts. Only the exact returned state is eligible."""
    require(s.install is not link.fix.LOAD and s.obtain is not link.fix.READ,'missing restoration proof')
    fit=fg.fit
    read_late,restore_late=s.obtain,s.install
    read_fit,restore_fit=fit.obtain,fit.Fitting.restore
    if offline:require(read_fit is not fg.READ and restore_fit is not fg.LOAD,'missing fit proof')
    late=[];closed=[]
    def bound(fn,pending):
        def read_state(d,cfg,required=True):
            pending.clear()
            row=fn(d,cfg,required)
            if row:
                require(row[0]['identity']==cfg and link.fix.parts(row[1])==row[0]['parts'],'generation')
                pending.append((row[1],copy.deepcopy(row[0]['parts']),copy.deepcopy(cfg)))
            return row
        return read_state
    def proof(pending,st):
        require(len(pending)==1,'missing mask record')
        known,parts,cfg=pending.pop()
        require(st is known and link.fix.parts(st)==parts,'wrong transfer')
        return cfg
    def apply_late(obj,q,st):
        cfg=proof(late,st);link.binding(obj.optim,obj.net.parameters())
        cols,units=declaration(cfg)
        m=probe(obj.net,cols,units)
        h=restore_late(obj,q,st)
        if records is not None:records.append((cfg['branch'],m))
        return h
    def apply_fit(obj,st):
        cfg=proof(closed,st);link.binding(obj.optim,obj.net.parameters())
        require(cfg['stage'] in ('W44','W45','T46'),'unknown mask')
        m=probe(obj.net,base.cols_for(cfg['stage']),cfg['inputs'].get('units'))
        restore_fit(obj,st)
        if records is not None:records.append((cfg['branch'],m))
    with contextlib.ExitStack()as stack:
        stack.enter_context(patch.multiple(s,obtain=bound(read_late,late),install=apply_late))
        if offline:
            stack.enter_context(patch.object(fit,'obtain',bound(read_fit,closed)))
            stack.enter_context(patch.object(fit.Fitting,'restore',apply_fit))
        yield
