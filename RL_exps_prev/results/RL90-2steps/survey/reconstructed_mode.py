"""Use the archive navigator as a frozen prior reconstructed anew from the two allowed readings."""
from functools import lru_cache
import site
import sys

import numpy as np

from composed import correction,early_score,late_scores
from policy import MOVES
from maze.interface import Observation
from maze.grid import destination


@lru_cache(1)
def navigator():
    try:
        import scipy.sparse
    except ImportError:
        sys.path.append(site.getusersitepackages())
        import scipy.sparse
    from maze.two_step import two_step_controller
    from maze.planning_resources import TwoStepView
    return two_step_controller,TwoStepView


@lru_cache(4096)
def hypotheses(view,previous):
    factory,as_budget=navigator()
    votes=[]
    for phase in ((0,1) if view.last_move is not None else (0,)):
        controller=factory("unseen-return")
        if view.moved and all(r is not None for r in previous):
            dx,dy=view.last_move.value
            x,y=view.position[0]-dx,view.position[1]-dy
            h,w=len(view.memory),len(view.memory[0])
            window=tuple("".join(view.memory[j][i] if 0<=j<h and 0<=i<w else "#" for i in range(x-1,x+2))
                         for j in range(y-1,y+2))
            assert all("?" not in r for r in window)
            # The caller excludes a current refill. Reconstruct both physically possible clock parities.
            prior=Observation(view.memory,window,(x,y),view.dx+dx,view.dy+dy,*previous,
                              view.fuel+1,view.health+int(phase==0),None,None)
            controller.strategy.choose(as_budget(**(vars(prior)|{"health":2*prior.health-(1-phase)})))
        controller.phase=1-phase
        votes.append(MOVES.index(controller.choose(view)))
    return tuple(votes)


def options():
    return [(0.,0,0.)]+[(gain,slack,gap) for slack in (3,9,99)
                       for gain,gap in ((.28,2.),(.7,.55),(1.5,1.2),(3.,4.))]


def scores(view,pair,params):
    tail=late_scores(view,pair,1)
    if tail is not None:
        return correction().adjust(view,pair,tail,True),True
    q=early_score(view,pair)
    gain,slack,limit=params
    if gain and max(view.fuel,view.health)<80 and min(view.fuel_distance,view.repair_distance)>0:
        legal=np.array([destination(view.window,(1,1),m) is not None for m in MOVES])
        if legal.sum()>1 and min(view.fuel-view.fuel_distance,2*view.health-1-view.repair_distance)<=slack:
            choices=np.sort(q[legal])
            if choices[-1]-choices[-2]<=limit:
                votes=hypotheses(view,pair)
                counts=np.bincount(votes,minlength=8)/len(votes)
                q=np.where(legal,q+gain*counts,-1.e6)
    return correction().adjust(view,pair,q,False),False
