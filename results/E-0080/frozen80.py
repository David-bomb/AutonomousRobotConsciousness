"""Фиксированная единая E80. Для каждого хода применяется текущий BlindView."""
import torch
from sensor_policy import MaskNet,Gate,Actor

def load_policy(weights):
    parts=torch.load(weights,map_location="cpu",weights_only=True)
    mask=MaskNet()
    gate=Gate()
    mask.load_state_dict(parts["mask"])
    gate.load_state_dict(parts["gate"])
    return Actor(mask.eval(),gate.eval(),head="joint",reveal="FR",force=False)

