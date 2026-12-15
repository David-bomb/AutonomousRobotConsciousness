"""Frozen entrance for one ordinary observation with two previous instrument readings."""
import json
import os

os.environ.pop("RL90_POSTERIOR", None)
os.environ.pop("RL90_COUPLED", None)
from fuel_policy import Policy


class Controller:
    def __init__(self, weights):
        self.policy = Policy(json.loads(weights)["weights"])
        self.previous = (None, None)

    def scores(self, view):
        pair = self.previous if view.last_move is not None else (None, None)
        value = self.policy.scores(view, pair)
        self.previous = view.fuel_distance, view.repair_distance
        return value


def load(weights):
    return Controller(weights)
