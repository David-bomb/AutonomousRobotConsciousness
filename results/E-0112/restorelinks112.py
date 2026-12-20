"""H-37/M-54. Scoped restoration for the signed late controls. No global modifications on import."""
from scope112 import *
import cutlist112
import contextlib,copy
from unittest.mock import patch
import safeexec112 as guards,stream112 as learn,transfer112 as donor,atomic112 as atomic
ENTRY=Path(__file__)
LOAD=learn.install
READ=learn.obtain
def parts(st):
    return {k:learn.fingerprint(v)for k,v in st.items()}
def preflight(l,q,st):
    # The queue class and method belong to the registered caller. Check that the state fits this receiver.
    require(set(vars(q))==set(st['queue']),'receiver fields')
    require(q.rng.keys()==st['queue']['rng'].keys()and st['counters']['groups']==st['queue']['i'],'queue binding')
    require(all(isinstance(g,learn.random.Random)for g in q.rng.values()),'generator type')
    atomic.fit_target(l,st)
    guards.online_guard.moment_dimensions(l,st)
    saved=learn.globals_rng()
    try:
        witness=atomic.shell(l)
        queue=copy.deepcopy(q)
        require(type(q)is type(queue)and q is not queue and all(q.rng[k] is not g for k,g in queue.rng.items()),'copy')
        h=LOAD(witness,queue,copy.deepcopy(st))
        require(parts(learn.full(witness,queue,h))==parts(st),'shadow state')
    finally:learn.apply_rng(saved)
def apply(l,q,st,proof):
    require(st is proof[0] and parts(st)==proof[1],'unverified or changed generation')
    preflight(l,q,st)
    return LOAD(l,q,copy.deepcopy(st))
@contextlib.contextmanager
def install(events=None):
    """The last observation must be the same object and have the same committed component digests.
    No new requirements on the subset of Adam slots used in a partially frozen policy.
    """
    require(learn.install is LOAD and learn.obtain is READ and donor.obtain is READ,'unrecognized restoration')
    require(learn.torch.optim.Adam.load_state_dict in (guards.ADAM,guards.independent),'unknown Adam implementation')
    latest=[]
    def checked_read(folder,cfg,required=True):
        latest.clear()
        record=READ(folder,cfg,required)
        if record:
            meta,state=record[:2]
            require(meta['identity']==cfg and meta['parts']==parts(state),'generation changed')
            latest.append((state,copy.deepcopy(meta['parts']),meta['semantic']))
        return record
    def checked_install(l,q,st):
        require(len(latest)==1,'no confirmed read')
        proof=latest.pop()
        h=apply(l,q,st,proof)
        require(parts(st)==proof[1] and parts(learn.full(l,q,h))==proof[1],'committed result')
        if events is not None:events.append(proof[2])
        return h
    with patch.object(learn.torch.optim.Adam,'load_state_dict',guards.independent),(
         patch.multiple(learn,obtain=checked_read,install=checked_install)),patch.object(donor,'obtain',checked_read):
        yield
