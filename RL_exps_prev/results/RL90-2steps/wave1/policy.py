"""Frozen action scores for a two-step robot with a renewable survey head."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p / "maze/interface.py").is_file()),
            Path(os.environ.get("DIPLOM_ROOT", "C:/Users/David/University/Diplom")))
sys.path.insert(0, str(ROOT))
from maze.interface import Move

prior = import_module("results.E-0016.prev-two.cautious_policy")
MOVES = tuple(Move)
LIB = ct.CDLL(str(HERE / "survey.dll"))
vector = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
LIB.survey_fields.argtypes = [ct.c_char_p, *([ct.c_int] * 6), vector, vector]
LIB.survey_fields.restype = None
WEIGHTS = ROOT / "results/verification-rl80/wave3-conservative/model.pt"
BASE_HASH = "f9bd509a7d4778f4d0e33cd1ad3924f8eb8a0923086c8448b42ac7ebddee35bf"


@lru_cache(maxsize=1)
def base():
    data = WEIGHTS.read_bytes()
    assert sha256(data).hexdigest() == BASE_HASH
    torch.set_num_threads(1)
    return prior.load(data)

@lru_cache(maxsize=6144)
@torch.inference_mode()
def archive_scores(v,pair):
    controller=base()
    packed=prior.base_parts(controller.early,v,pair)
    q,legal=packed[:2]
    k,slack=prior.urgency(v)
    if v.fuel_distance is None or legal.sum()<2 or not 0<=slack<=2:
        return q
    x,enabled=prior.design(v,pair,prior.evidence(v,pair),packed)
    if not enabled:return q
    own=int(q.argmax())
    logits=controller.correction(torch.from_numpy(x[None]),torch.from_numpy(legal[None]),torch.tensor([own]))[0]
    values=(logits[:,0].sigmoid()+.12*logits[:,2:5].softmax(1)[:,0]+.16*logits[:,1].sigmoid()).numpy()
    values=np.where(legal,values,-1.e6)
    return values if values.max()-values[own]>controller.threshold else q


@lru_cache(maxsize=6144)
def incumbent(v, pair, scale, late):
    net = base()
    if scale != 1 and not late:
        from dataclasses import replace
        v = replace(v, health=min(100, round(v.health * scale)))
    if late:
        features, legal = net.late.directions(v)
        return np.where(legal, features @ net.linear, -1e6)
    return archive_scores(v,pair)


class Controller:
    def __init__(self, config):
        self.config = config
        self.weights = np.array(config["route"], dtype=np.float64)
        self.previous = (None, None)

    def scores(self, v):
        pair = self.previous if v.last_move is not None else (None, None)
        self.previous = (v.fuel_distance, v.repair_distance)
        return self.stateless(v, pair)

    def stateless(self, v, pair):
        x, y = v.position
        w, h = len(v.memory[0]), len(v.memory)
        fields = np.empty((6, 8))
        LIB.survey_fields("".join(v.memory).encode("ascii"), w, h, y*w+x,
                          (y+v.dy)*w+x+v.dx, v.fuel, v.health, self.weights, fields)
        gate = self.config["gate"]
        late = prior.complete(v.memory)
        for channel in (0, 1):
            if fields[channel].max() > -1e5:
                return fields[channel]
        if gate and late and fields[3].max() > -1e5:
            return fields[3]
        return incumbent(v, pair, self.config["health_scale"], late)

    def choose(self, v):
        return MOVES[int(self.scores(v).argmax())]


def load(data):
    return Controller(json.loads(data))
