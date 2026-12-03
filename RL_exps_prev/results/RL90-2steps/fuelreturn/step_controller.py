"""One-call-per-step adapter retaining the permitted two previous gauge readings."""
from fuel_policy import load as frozen

class Controller:
    def __init__(self,path=None):
        self.policy=frozen(path)
        self.previous=(None,None)
    def scores(self,view):
        previous=(None,None) if view.last_move is None else self.previous
        q=self.policy.scores(view,previous)
        self.previous=(view.fuel_distance,view.repair_distance)
        return q
def load(path=None):
    return Controller(path)
