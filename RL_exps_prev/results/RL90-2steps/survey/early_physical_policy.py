"""Rank early moves by their measured terminal advantage under frozen wave9 continuation."""
from functools import lru_cache

import numpy as np
from composed import correction, late_scores
from directional import DX, DY
from global_atlas import HERE, parent
from goal_model import observed_input
from opening_model import estimates


def features(image, perm, prior, aux):
    z = image[-26:].astype(float) - 100
    board = image[:-26].reshape(25, 25)
    u, v = np.array(DX)[perm], np.array(DY)[perm]
    legal = prior > -1e5
    own = prior.argmax()
    stock = np.array([z[22], 2*z[23]-1])
    distance = z[10:12]
    slack = stock - distance
    priority = -slack/5 + .8*np.clip((stock[::-1]-2*distance-distance[::-1])/8, -3, 3)
    priority[distance == 0] = -100
    weight = np.exp(np.clip(priority-priority.max(), -30, 0))
    weight /= weight.sum()
    urgency = np.clip((12-slack.min())/12, 0, 1)
    heading = (u*z[14] + v*z[15]) / np.maximum(1, abs(u)+abs(v))
    margin = np.clip(prior-prior[own], -4, 0)
    service = aux[:, :2] @ weight
    fields = [margin, np.arange(8) == own, *aux.T, service, urgency*service,
              margin*urgency, heading, heading*urgency,
              heading*(weight @ np.clip(z[12:14], -1, 1)), abs(u*v)]
    nearer = z[:10].reshape(5, 2)
    for i, (x, y) in enumerate(nearer):
        direction = (x*u + y*v) / max(1, abs(x)+abs(y))
        fields.append(direction if i == 4 else direction*weight[i//2])
    for depth in (2, 3, 4):
        cells = board[12+depth*v, 12+depth*u]
        fields.extend((cells == 0, cells == 1, (cells == 0)*urgency))
    x = np.column_stack(fields).astype(float)
    public = np.r_[slack.clip(-12, 32)/16, np.clip(z[12:14], -1, 1), weight[0],
                   legal.sum()/4, (board != 0).mean(), urgency, x[own, 2:8], x[own, 11:14]]
    return x, public


@lru_cache(1)
def weights():
    with np.load(HERE / "early-physical-weights.npz") as saved:
        return saved["rank"].copy(), saved["risk"].copy()


def options():
    return [(0., 0.)] + [(cutoff, risk) for risk in (0., .18, .32)
                          for cutoff in (.15, .45, .85, 1.4)]


@lru_cache(2048)
def prediction(view, pair):
    q = parent().adjust(view, pair)
    image, perm = observed_input(view, pair)
    x, state = features(image[0], perm, q, estimates(view, pair))
    rank, risk = weights()
    return x @ rank, float(1/(1+np.exp(-np.clip(np.r_[state, 1.] @ risk, -30, 30))))


def scores(view, pair, config):
    tail = late_scores(view, pair, 1)
    if tail is not None:
        return correction().adjust(view, pair, tail, True), True
    q = parent().adjust(view, pair)
    threshold, risk = config
    if not threshold or not view.moved or max(view.fuel, view.health) >= 95 or (q > -1e5).sum() < 2:
        return q, False
    values, failure = prediction(view, pair)
    if failure < risk:
        return q, False
    own = q.argmax()
    best = np.where(q > -1e5, values, -1e6).argmax()
    if best == own or values[best] - values[own] < threshold:
        return q, False
    result = q.copy()
    result[best] = q[own] + 1
    return result, False
