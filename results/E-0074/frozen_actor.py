"""Замороженный детерминированный актор E74. Один BlindView на шаг."""
import torch
from ports import Actor, PortNet


def load_policy(weights):
    net = PortNet()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return Actor(net.eval(), "H", "cycle").choose
