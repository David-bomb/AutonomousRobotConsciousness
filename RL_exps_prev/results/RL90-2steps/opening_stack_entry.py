"""Combine already frozen early heads by which changes the common ancestor's chosen move."""
from functools import lru_cache
import json
from pathlib import Path
import sys


class Shared:
    def __init__(self,root):
        folder=root/"results/RL90-2steps"
        sys.path.insert(0,str(folder/"wave9"))
        from first_combined import Solver
        self.first=Solver(root,False)
        sys.path.insert(0,str(folder/"wave6"))
        from final_entry import load as opening
        self.opening=opening((folder/"wave6/selection.json").read_bytes())

    @lru_cache(2048)
    def open_score(self,v,pair):
        return self.opening.score(v,pair,self.opening.parameters)[0]

    def scores(self,v,pair,mode):
        if mode=="opening":return self.open_score(v,pair)
        if mode=="first":return self.first.adjust(v,pair)
        before=self.first.first.baseline(v,pair)
        a=self.first.adjust(v,pair)
        b=self.open_score(v,pair)
        if mode=="first-then-opening":
            return a if a.argmax()!=before.argmax() else b
        if mode=="opening-then-first":
            return b if b.argmax()!=before.argmax() else a
        raise ValueError(mode)


@lru_cache(1)
def shared(root):return Shared(root)


class Controller:
    def __init__(self,root,mode):
        self.model=shared(root)
        self.mode=mode
        self.previous=(None,None)

    def scores(self,v):
        pair=self.previous if v.last_move is not None else (None,None)
        self.previous=v.fuel_distance,v.repair_distance
        return self.model.scores(v,pair,self.mode)


def load(weights):
    root=next(p for p in Path(__file__).resolve().parents if (p/"maze/environment.py").is_file())
    return Controller(root,json.loads(weights)["family"])
