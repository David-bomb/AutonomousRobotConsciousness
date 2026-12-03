"""One concrete second action per observation across the complete mixed posterior."""
import ctypes
if __package__:
    from .temperature_controller import HERE, parent, common, np, Controller
else:
    from temperature_controller import HERE, parent, common, np, Controller

MODES = {k + "-" + suffix: (base, index, strict)
         for k,base in (("plan","probePlanRisk"),("adapt","probeAdapt"))
         for suffix,index,strict in (("old",None,False),("distance",0,False),("window",1,False),
                                    ("distance-all",0,True),("window-all",1,True))}
NATIVE = str(HERE / "precise.dll")
PRIOR = str(HERE / "maps.bin")


def second_values(view, previous):
    sample = parent.conditional(view, previous, prior=PRIOR, native=NATIVE)
    if sample is None:
        return None
    lib = parent.engine(PRIOR,NATIVE)
    old = np.empty((3,8,7))
    grouped = np.empty((8,7))
    strict = np.empty((2,8,7))
    lib.probe_readout.argtypes = [parent.FLOAT]
    lib.probe_readout.restype = None
    lib.probe_readout(old)
    lib.mixed_readout.argtypes = [parent.FLOAT,parent.FLOAT]
    lib.mixed_readout.restype = None
    lib.mixed_readout(grouped,strict)
    return sample,old,grouped,strict


def action_groups():
    read = parent.engine(PRIOR,NATIVE).group_readout
    read.argtypes = [ctypes.c_int,parent.INT,parent.FLOAT]
    read.restype = ctypes.c_int
    rows = []
    meta, q = np.empty(5,dtype="i4"),np.empty(8)
    while read(len(rows),meta,q):
        rows.append((meta.copy(),q.copy()))
    return rows


def scores_with(view,previous,q,data,mode):
    if data is None:
        return q
    policy,index,strict = MODES[mode]
    sample,old,grouped,values = data
    active = old
    if strict:
        active = np.broadcast_to(values[index], old.shape)
    elif index is not None:
        active = old.copy()
        active[:,:,3] = grouped[:,index]
    return parent.adjustment(view,q,(sample,active),policy,previous)


class PreciseController(Controller):
    def __init__(self,mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode=mode
        self.policy=common.base()
        self.reset()

    def scores(self,view,previous=None):
        if previous is None:
            previous=self.previous if view.last_move else (None,None)
            self.previous=view.fuel_distance,view.repair_distance
        q=np.asarray(self.policy.scores(view,previous))
        return scores_with(view,previous,q,second_values(view,previous),self.mode)


def load(mode="plan-window-all"):
    return PreciseController(mode)
