"""Four frozen teacher machines. This module is never imported by the public student."""
from functools import lru_cache
from policy_impl import ROOT,G,GWEIGHTS,guard,frozen,load_source,MOVES

E24=ROOT/"results/E-0024";E27=ROOT/"results/E-0027";E35=ROOT/"results/E-0035"
WEIGHTS=(GWEIGHTS,E24/"runs/L02/frozen.pt",E27/"runs/Q04T/u6.pt",E35/"runs/P03D/frozen.pt")
HASHES=("a48044255ad37f80dc8f14ab406f363513eff776e07473f276849afd06b1c980",
        "507043cec4a4ec466222f34d7ff66ef6c0463eb97e9c2793c61ccf80bb917475",
        "12c587c07782311580ed5f2d66e3fb80841583e8619b9a02f32aa501028ec647",
        "179061155618109921493cda21436dfab09e94f573e55bbdb4f17a70f235a762")

@lru_cache(maxsize=1)
def models():
    import hashlib
    for p,w in zip(WEIGHTS,HASHES):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==w
    terrace=load_source("e42_terrace",E24/"policy_impl.py")
    rooms=load_source("e42_rooms",E27/"policy_impl.py")
    field=load_source("e42_field",E35/"policy_impl.py")
    return ((guard.GuardedPolicy,frozen()[0]),(terrace.Policy,terrace.load_policy(WEIGHTS[1]).net),
            (rooms.Policy,rooms.load_policy(WEIGHTS[2]).head),(field.Policy,field.load_policy(WEIGHTS[3]).net))

class Experts:
    def __init__(self):
        self.actors=[factory(net) for factory,net in models()]
        # Caches are functions of (actor, full immutable BlindView) and can be discarded between branches.
        self.action=lru_cache(maxsize=1024)(self._action)
    def _action(self,j,v):return MOVES.index(self.actors[j](v))
