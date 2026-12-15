"""Sample complete terrain using only public geometry and compare its possible sensor readings."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BYTE = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
INT = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
DOUBLE = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")


@lru_cache(1)
def library():
    dll = ct.CDLL(str(HERE / "growth_sampler.dll"))
    dll.native_growth.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.c_uint, ct.c_int, BYTE, DOUBLE]
    dll.growth_gauges.argtypes = [BYTE, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, INT, INT]
    return dll


def propose(memory, w, h, family, count, seed):
    maps = np.empty((count, w*h), np.uint8)
    logs = np.empty(count, np.float64)
    n = library().native_growth(memory, w, h, family, seed, count, maps, logs)
    assert 0 <= n <= count
    return maps[:n], logs[:n]


def readings(maps, args):
    raw, w, h, p, prev, _, _, _, _, _, _, _ = args
    sites = np.array([i for c in b"FR" for i, v in enumerate(raw) if v == c], np.int32)
    assert sites.shape == (4,)
    output = np.zeros((len(maps), 2, 10), np.int32)
    assert library().growth_gauges(maps, w, h, len(maps), p, prev, sites, output) == 1
    return output


def compatible(values, args):
    current = np.array(args[6:8])
    previous = np.array(args[8:10])
    return (values[:, :, 0] == current).all(1) & ((previous < 0) | (values[:, :, 1] == previous)).all(1)


def rates(data, logs):
    if not len(logs):
        return None
    weights = np.exp(logs - np.max(logs))
    weights /= weights.sum()
    return dict(fuel=(weights @ (data[:, 0, 2:] == -1)).tolist(),
                repair=(weights @ (data[:, 1, 2:] == -1)).tolist(),
                ess=float(1 / np.square(weights).sum()), count=len(logs))
