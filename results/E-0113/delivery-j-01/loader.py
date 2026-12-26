"""Исполнение одного сверенного снимка J на публичном BlindView."""
import hashlib
import io
import json
import os
from pathlib import Path
import types

import numpy as np
import torch
from torch import nn

from maze.interface import Move
from policy import BlindView

BASE = Path(__file__).resolve().parent.parent
WEIGHTS = BASE / "runs" / "j-transfer" / "blocks" / "0005" / "weights.pt"
SOURCE = BASE / "archives" / "J-before-01" / "policy_impl.py"
FILE_SHA = "8d130546be879c8377a7a66ece5cf49ccdaa373b18a8b605ccccdbe3c712db78"
MODEL_SHA = "b1dda9de4cfb54cc689bef7b08ce6b50df3d57b8ba399fcb52b0d805fc7c4b45"
PARENT_SHA = "faad6b539c5f0d703fa05f7eaa069b00e9a4a19113e5359e8447f42b4d2d0adc"
SOURCE_SHA = "ebe3cb3cd3cc9a8a57e2178d958bb7c1018555d0fbabd9a455ffe079a5750832"


def _checked(file, expected):
    payload = Path(file).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Неверный SHA-256 файла {file}")
    return payload


def _digest(state):
    """Канонический SHA-256 для словаря именованных тензоров E-0113."""
    stream = hashlib.sha256()

    def piece(raw):
        stream.update(len(raw).to_bytes(8, "big"))
        stream.update(raw)

    def tag(value):
        piece(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode())

    tag(("map", len(state)))
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        tag(("str", name))
        tag(("tensor", str(tensor.dtype), list(tensor.shape)))
        piece(tensor.numpy().tobytes())
    return stream.hexdigest()


class Start(nn.Sequential):
    """Обе поправки действуют ровно до первой попытки движения."""
    def __init__(self, head):
        super().__init__(*head)
        self.register_buffer("beta", torch.zeros(71))
        self.shift = nn.Parameter(torch.zeros(128), requires_grad=False)
        self.register_buffer("axis", torch.tensor([0., 1., 0., -1., 0., 0., 0., 0.]), persistent=False)

    def forward(self, x):
        first = x[:, 623:624] == 1.
        u = self[0](x)
        z = self[2](self[1](torch.where(first, u + self.shift, u)))
        delta = torch.relu((x[:, 544:615] * self.beta).sum(1, keepdim=True))
        return torch.where(first, z + delta * self.axis, z)


def _profile(device):
    if device not in ("cpu", "cuda") or torch.get_default_dtype() != torch.float32:
        raise ValueError("Ожидается cpu или cuda с float32")
    if device == "cuda":
        ok = (os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
              and torch.cuda.is_available()
              and torch.are_deterministic_algorithms_enabled()
              and not torch.is_deterministic_algorithms_warn_only_enabled()
              and torch.backends.cudnn.deterministic
              and not torch.backends.cudnn.benchmark
              and not torch.backends.cuda.matmul.allow_tf32
              and not torch.backends.cudnn.allow_tf32
              and torch.get_num_threads() == 1)
        if not ok:
            raise RuntimeError("Для CUDA сначала включите строгий режим из README")


class Policy:
    def __init__(self, weights=WEIGHTS, *, device="cuda"):
        _profile(device)
        api = types.ModuleType("archived_j_encoder")
        exec(compile(_checked(SOURCE, SOURCE_SHA), str(SOURCE), "exec"), api.__dict__)
        if api.MOVES != tuple(Move) or tuple(m.value for m in Move) != (
                (0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1)):
            raise RuntimeError("Другой порядок команд")
        state = torch.load(io.BytesIO(_checked(weights, FILE_SHA)), map_location="cpu", weights_only=True)
        parent = {k: v for k, v in state.items() if k not in ("head.beta", "head.shift")}
        if _digest(state) != MODEL_SHA or _digest(parent) != PARENT_SHA:
            raise ValueError("Не совпали параметры или базовая сеть")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            net = api.Navigator("cnn")
            net.head = Start(net.head)
        net.load_state_dict(state, strict=True)
        self._api = api
        self._device = device
        self._net = net.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def scores(self, views):
        """Вход от 1 до 32 наблюдений. Порядок столбцов совпадает с Move."""
        if not 1 <= len(views) <= 32 or any(type(v) is not BlindView for v in views):
            raise TypeError("Ожидается от 1 до 32 наблюдений BlindView")
        _profile(self._device)
        items = [self._api.encode(v) for v in views]
        batch = self._api.batch(items + [items[0]] * (32 - len(items)), self._device)
        with torch.autocast(device_type=self._device, enabled=False):
            logits = self._net(*batch)[:len(views)].cpu().numpy()
        if not np.isfinite(logits).all():
            raise RuntimeError("Некорректные оценки действий")
        return logits

    def __call__(self, view):
        return self._api.MOVES[int(self.scores([view])[0].argmax())]


def load_policy(weights=WEIGHTS, *, device="cuda"):
    return Policy(weights, device=device)
