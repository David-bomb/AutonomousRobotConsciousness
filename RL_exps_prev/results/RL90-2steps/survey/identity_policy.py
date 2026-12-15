"""Select an individual destination using estimated completion margins and legal sensor evidence."""
from functools import lru_cache
import numpy as np
from identity_model import predictions
from rescue_model import reference
from policy import MOVES
from maze.grid import destination


def options():
    # Safety scenario, expected margin scale, distance scale, correction strength, exit included.
    return [(1, 1., 12., 0., False)] + [
        (scenario, safety, distance, scale, use_exit)
        for scenario, safety, distance in [(0, 1.5, 9.), (1, 2.5, 11.), (2, 4., 14.)]
        for scale, use_exit in [(.65, False), (1.4, False), (.8, True), (1.7, True)]]


@lru_cache(4096)
def fields(view, previous):
    q, legal, _, _, nearest = reference(view, previous)
    gradient, distance, viability, margin = predictions(view, previous)
    measured = np.array([view.fuel_distance, view.repair_distance])
    stock = np.array([view.fuel, 2 * view.health - 1])
    # For a unique closest site, the real instrument also measures this individual site.
    corrected = gradient.copy()
    for k in range(2):
        lo = 2 * k
        local = distance[lo:lo + 2]
        weights = np.exp(-(local - local.min()) / 3.)
        weights /= weights.sum()
        confidence = np.clip(2 * weights - 1, 0, 1)
        corrected[:, lo:lo + 2] += confidence * (nearest[:, k, None] - corrected[:, lo:lo + 2])
    return q, legal, corrected, distance, viability, margin, measured, stock


def scores(view, previous, parameters):
    legal = np.array([destination(view.window, (1, 1), m) is not None for m in MOVES])
    if legal.sum() == 1:
        return np.where(legal, 0., -1.e6)
    scenario, safety, cost_scale, strength, use_exit = parameters
    if not strength:
        return reference(view, previous)[0]
    q, legal, gradient, distance, viability, margin, measured, stock = fields(view, previous)
    distance = distance.copy()
    priority = np.zeros(5)
    for k in range(2):
        sl = slice(k * 2, k * 2 + 2)
        distance[sl] += measured[k] - distance[sl].min()
        priority[sl] = -max(-12, min(20, stock[k] - measured[k])) / 6
        if measured[k] == 0:
            priority[sl] -= 12
    priority[4] = .5 if use_exit else -100
    logits = priority - distance / cost_scale + safety * np.log(viability[:, scenario].clip(.015, 1.))
    logits += .55 * np.clip(margin[:, scenario] / 12., -2., 2.)
    weights = np.exp((logits - logits.max()).clip(-40, 0))
    weights /= weights.sum()
    return np.where(legal, q + strength * (gradient @ weights), -1.e6)
