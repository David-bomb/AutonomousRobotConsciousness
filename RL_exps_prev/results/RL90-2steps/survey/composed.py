"""Apply a frozen post-service correction to independently learned early-action heads."""
from functools import lru_cache
from pathlib import Path
import sys
from rescue_model import reference

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "departure"))
sys.path.insert(0, str(HERE.parent / "fuelreturn"))
from fuel_policy import load
from runtime import early_score
from departure_v2 import load as original_departure
from release_phase import load as learned_departure


@lru_cache(2)
def departure(mode):
    return learned_departure() if mode else original_departure()


@lru_cache(1)
def correction():
    return load()


def options():
    core=[(early, late) for late in (0, 1)
          for early in ("pilot", "head", "identity", "rescued", "risk", "blend")]
    return core+[(early,1) for early in ("vector-all","vector-tight","branches-all","branches-tight")]


@lru_cache(2)
def actor(name):
    import torch
    from vector_policy import ActorCritic
    net=ActorCritic()
    net.load_state_dict(torch.load(HERE/(name+".pt"),map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False)


@lru_cache(8192)
def score_early(view, previous, method):
    if method == "head":
        return early_score(view, previous)
    if method == "identity":
        from identity_policy import scores
        return scores(view, previous, (0, 1.5, 9., 1.7, True))
    if method == "rescued":
        from rescue_model import scores
        return scores(view, previous, (.60, 99))
    if method == "risk":
        from risk_model import scores
        return scores(view, previous, (.5, .2, 1., .4))
    if method.startswith(("vector-","branches-")):
        import numpy as np
        import torch
        from goal_model import observed_input
        base, legal, *_=reference(view,previous)
        if method.endswith("-tight"):
            base=early_score(view,previous)
        if method.endswith("-tight") and min(view.fuel-view.fuel_distance,2*view.health-1-view.repair_distance)>4:
            return base
        name="branch-actor" if method.startswith("branches") else "vector-actor"
        x,perm=observed_input(view,previous)
        with torch.inference_mode():
            q=actor(name)(torch.from_numpy(x))[0][0].numpy()[perm]
        strength=.08 if method=="branches-tight" else .18
        return np.where(legal,base+strength*(q-q[legal].max()),-1.e6)
    pilot = reference(view, previous)[0]
    if method == "pilot":
        return pilot
    return .5 * (pilot + early_score(view, previous))


@lru_cache(4096)
def late_scores(view, previous, mode):
    return departure(mode).decide(view, previous)


def scores(view, previous, config):
    method, mode = config
    q = late_scores(view, previous, mode)
    active = q is not None
    if not active:
        q = score_early(view, previous, method)
    return correction().adjust(view, previous, q, active), active
